"""The throttled-GPU Fault type: a GPU too hot to run at full speed.

Symptoms start 8 to 12 hours before the Lab clock, in two stages. First the
temperature climbs to the GPU's limit at full speed. Then the GPU lowers its
clock to stay at that limit. The same work now takes longer, so utilization
rises, and the driver logs the clock it holds once that is clearly too low.
"""

from __future__ import annotations

from ops_desk.lab.fault_types.decline import Decline
from ops_desk.lab.fault_types.interface import FaultSite, Symptoms
from ops_desk.lab.models import Gpu, Rack
from ops_desk.lab.telemetry import GPU_METRICS, LogLine, SeriesKey, Timeline

# How far through the decline the GPU reaches its limit and starts to slow down.
_LIMIT_REACHED = 0.4
# The driver reports on every 2nd metric sample: every hour.
_DRIVER_EVERY = 2
_BUSY_PERCENT = 97
# The driver stays quiet until the clock is 5% below the slowest healthy one.
# A warning about a clock a healthy GPU can have would contradict the metrics.
_HEALTHY_CLOCK = GPU_METRICS["gpu_clock_mhz"]
_REPORTED_BELOW_MHZ = 0.95 * (_HEALTHY_CLOCK.low - _HEALTHY_CLOCK.jitter)


class ThrottledGpu:
    name = "throttled-gpu"

    def target_problem(self, target: str, rack: Rack) -> str | None:
        if any(gpu.host == target for gpu in rack.gpus):
            return None
        if any(host.name == target for host in rack.hosts):
            return f"host '{target}' has no GPU; a {self.name} Fault needs a host with one"
        return f"no host named '{target}' in this Scenario; a {self.name} Fault needs a host"

    def symptoms(self, site: FaultSite) -> Symptoms:
        rng = site.rng
        timeline = site.timeline
        gpu = next(gpu for gpu in site.rack.gpus if gpu.host == site.target)
        progress = Decline.draw(rng, timeline).progress
        heating = [min(1.0, p / _LIMIT_REACHED) for p in progress]
        slowing = [max(0.0, (p - _LIMIT_REACHED) / (1 - _LIMIT_REACHED)) for p in progress]

        temperature_key = SeriesKey(site.target, "gpu_temperature_c")
        clock_key = SeriesKey(site.target, "gpu_clock_mhz")
        utilization_key = SeriesKey(site.target, "gpu_utilization_percent")

        temperature = tuple(
            float(round(healthy + (gpu.throttle_temperature_c + rng.uniform(-1, 1) - healthy) * h))
            for healthy, h in zip(site.metrics[temperature_key], heating, strict=True)
        )
        lost_speed = rng.uniform(0.4, 0.6)
        clock = tuple(
            float(round(healthy * (1 - lost_speed * s * rng.uniform(0.92, 1.08))))
            for healthy, s in zip(site.metrics[clock_key], slowing, strict=True)
        )
        utilization = tuple(
            float(round(healthy + (_BUSY_PERCENT + rng.uniform(-3, 3) - healthy) * s))
            for healthy, s in zip(site.metrics[utilization_key], slowing, strict=True)
        )
        return Symptoms(
            metrics={
                temperature_key: temperature,
                clock_key: clock,
                utilization_key: utilization,
            },
            logs=_driver_lines(gpu, timeline, temperature, clock),
        )


def _driver_lines(
    gpu: Gpu,
    timeline: Timeline,
    temperature: tuple[float, ...],
    clock: tuple[float, ...],
) -> tuple[LogLine, ...]:
    """The driver's reports, with the same readings the metrics show at that moment."""
    return tuple(
        LogLine(
            at=timeline.samples[index],
            subject=gpu.host,
            source="kernel",
            level="warning",
            message=(
                f"gpu {gpu.index}: temperature {int(temperature[index])} C "
                f"(limit {gpu.throttle_temperature_c} C), clock held at {int(clock[index])} MHz "
                f"(maximum {gpu.max_clock_mhz} MHz)"
            ),
        )
        for index in range(0, len(timeline.samples), _DRIVER_EVERY)
        if clock[index] < _REPORTED_BELOW_MHZ
    )
