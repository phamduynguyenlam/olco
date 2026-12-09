"""Opt-in update timings and independent NVIDIA telemetry snapshots."""
from collections import defaultdict
from contextlib import contextmanager
import os
import subprocess
from threading import Event, Thread
from time import perf_counter

import torch


STAGES = ('fresh_forward','replay_forward','backward','grad_clip','adam',
          'loss_finite_check','grad_norm_fp64','grad_norm_finite_check','grad_scale')
PROFILE_FIELDS = (
    *(f'profile_{stage}_{kind}_ms' for stage in STAGES for kind in ('wall','cuda')),
    'profile_steps','profile_gpu_samples','profile_gpu_util_mean','profile_gpu_util_max',
    'profile_gpu_clock_sm_mean_mhz','profile_gpu_clock_sm_min_mhz',
    'profile_gpu_clock_memory_mean_mhz','profile_gpu_telemetry_status',
)


class UpdateProfile:
    def __init__(self, device):
        self.device = torch.device(device)
        self.wall = defaultdict(float)
        self.events = defaultdict(list)
        self.steps = 0
        self.active = True
        self.stop = Event()
        self.samples = []
        self.telemetry_status = 'cpu'
        self.thread = None
        if self.device.type=='cuda':
            # UUID keeps CUDA_VISIBLE_DEVICES remapping consistent with nvidia-smi.
            properties = torch.cuda.get_device_properties(self.device)
            identity = getattr(properties,'uuid',None)
            visible = os.environ.get('CUDA_VISIBLE_DEVICES')
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            self.gpu_id = str(identity) if identity else (
                visible.split(',')[index].strip() if visible else str(index))
            if identity and not self.gpu_id.startswith(('GPU-','MIG-')):
                self.gpu_id = 'GPU-'+self.gpu_id
            self.telemetry_status = 'pending'
            self.thread = Thread(target=self._monitor,daemon=True)
            self.thread.start()

    def _monitor(self):
        while not self.stop.is_set():
            try:
                result = subprocess.run(
                    ['nvidia-smi','-i',self.gpu_id,
                     '--query-gpu=utilization.gpu,clocks.current.sm,clocks.current.memory',
                     '--format=csv,noheader,nounits'],
                    capture_output=True,text=True,timeout=2,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                if result.returncode:
                    self.telemetry_status = 'unavailable'
                    return
                values = tuple(float(value.strip()) for value in result.stdout.strip().split(','))
                if len(values)!=3:
                    self.telemetry_status = 'unavailable'
                    return
                self.samples.append(values)
                self.telemetry_status = 'ok'
            except (OSError,ValueError,subprocess.TimeoutExpired):
                self.telemetry_status = 'unavailable'
                return
            self.stop.wait(.5)

    @contextmanager
    def stage(self, name):
        if not self.active:
            yield
            return
        start = end = None
        if self.device.type=='cuda':
            with torch.cuda.device(self.device):
                start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
        wall_start = perf_counter()
        try:
            yield
        finally:
            if end is not None:
                end.record(torch.cuda.current_stream(self.device))
                self.events[name].append((start,end))
            self.wall[name] += (perf_counter()-wall_start)*1000

    def finish(self):
        self.active = False
        if self.device.type=='cuda':
            # Resolve all timing events once after the update loop.
            torch.cuda.synchronize(self.device)
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2.5)
        metrics = dict(profile_steps=self.steps)
        for stage in STAGES:
            metrics[f'profile_{stage}_wall_ms'] = self.wall[stage]
            metrics[f'profile_{stage}_cuda_ms'] = (
                sum(start.elapsed_time(end) for start,end in self.events[stage])
                if self.device.type=='cuda' else None)
        samples = tuple(self.samples)
        metrics.update(profile_gpu_samples=len(samples),profile_gpu_telemetry_status=self.telemetry_status)
        if samples:
            utilization,sm,memory = zip(*samples,strict=True)
            metrics.update(profile_gpu_util_mean=sum(utilization)/len(samples),profile_gpu_util_max=max(utilization),
                           profile_gpu_clock_sm_mean_mhz=sum(sm)/len(samples),
                           profile_gpu_clock_sm_min_mhz=min(sm),
                           profile_gpu_clock_memory_mean_mhz=sum(memory)/len(samples))
        return metrics
