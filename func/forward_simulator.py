import warnings

import deepwave
import torch


class RickerSourceGenerator:
    def __init__(self, freq: float, peak_time: float = None, invert_polarity: bool = True):
        self.freq = freq
        self.peak_time = peak_time if peak_time is not None else 1.0 / freq
        self.invert_polarity = invert_polarity

    def generate_amplitudes(self, nt: int, dt: float, offset_time: float, source_locations: torch.Tensor) -> torch.Tensor:
        offset_nt = int(offset_time / dt)
        if offset_nt >= nt:
            raise ValueError("Offset time exceeds number of samples")
        single = torch.zeros(nt, device=source_locations.device)
        single[offset_nt:] = deepwave.wavelets.ricker(self.freq, nt - offset_nt, dt, self.peak_time)
        if self.invert_polarity:
            single = -single
        amps = torch.zeros(source_locations.shape[0], source_locations.shape[1], nt, device=source_locations.device)
        for shot_idx in range(source_locations.shape[0]):
            for src_idx in range(source_locations.shape[1]):
                amps[shot_idx, src_idx, :] = single
        return amps


class ForwardSimulator:
    """Deepwave-based acoustic forward modeling simulator."""

    def __init__(
        self,
        nz: int,
        nx: int,
        dx: float,
        dt: float,
        nt: int,
        shots: int,
        source_generator: RickerSourceGenerator,
        source_spacing: int = None,
        first_source_offset: int = None,
        source_depth: int = 0,
        receivers_per_shot: int = None,
        receivers_depth: int = 0,
        receivers_spacing: int = None,
        first_receivers_offset: int = None,
        simulation_scale: float = 1.0,
        pml_width: int = 20,
        accuracy_order: int = 4,
        device: str = None,
        max_vel: float = None,
        pml_freq: float = 25.0,
        offset_time: float = 0.0,
    ):
        self.nz = nz
        self.nx = nx
        self.dx = dx
        self.dt = dt
        self.nt = nt
        self.shots = shots
        self.source_generator = source_generator
        self.source_spacing = source_spacing
        self.first_source_offset = first_source_offset
        self.source_depth = source_depth
        self.receivers_per_shot = receivers_per_shot
        self.receivers_depth = receivers_depth
        self.receivers_spacing = receivers_spacing
        self.first_receivers_offset = first_receivers_offset
        self.simulation_scale = simulation_scale
        self.pml_width = pml_width
        self.accuracy_order = accuracy_order
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_vel = max_vel
        self.pml_freq = pml_freq
        self.offset_time = offset_time

        self._nz = int(self.nz * self.simulation_scale)
        self._nx = int(self.nx * self.simulation_scale)
        self._grid_spacing = self.dx / self.simulation_scale

        self._sources_location = self._compute_sources_location()
        self._receivers_location = self._compute_receivers_location()

    def _compute_sources_location(self) -> torch.Tensor:
        locations = torch.zeros((self.shots, 1, 2), dtype=torch.long)
        locations[:, :, 1] = self.source_depth
        if self.source_spacing is not None:
            offset = self.first_source_offset if self.first_source_offset is not None else 0
            locations[:, :, 0] = (torch.arange(self.shots) * self.source_spacing + offset).to(torch.long).view(self.shots, 1)
        else:
            locations[:, :, 0] = torch.round(torch.linspace(0, self._nx - 1, self.shots)).to(torch.long).view(self.shots, 1)
        return locations.cpu()

    def _compute_receivers_location(self) -> torch.Tensor:
        assert self.receivers_per_shot is not None
        locations = torch.zeros((self.shots, self.receivers_per_shot, 2), dtype=torch.long)
        locations[:, :, 1] = self.receivers_depth
        if self.receivers_spacing is not None:
            offset = self.first_receivers_offset if self.first_receivers_offset is not None else 0
            locations[:, :, 0] = (torch.arange(self.receivers_per_shot) * self.receivers_spacing + offset).repeat(self.shots, 1).to(torch.long)
        else:
            locations[:, :, 0] = torch.round(torch.linspace(0, self._nx - 1, self.receivers_per_shot)).repeat(self.shots, 1).to(torch.long)
        return locations.cpu()

    def _compute_vmodel(self, vmodel: torch.Tensor):
        velocity = torch.nn.functional.interpolate(
            vmodel.unsqueeze(0).unsqueeze(0),
            size=(self._nx, self._nz),
            mode="bilinear",
            align_corners=False,
        ).to(torch.float)[0, 0].to(self.device)
        if self.pml_width > 0:
            velocity = torch.nn.functional.pad(
                velocity.unsqueeze(0).unsqueeze(0),
                (self.pml_width, self.pml_width, self.pml_width, self.pml_width),
                mode="reflect",
            )[0, 0].to(self.device)
        self._vmodel = velocity

    def _forward_check(self, velocity: torch.Tensor):
        if len(velocity.shape) != 2:
            raise ValueError("v must be a 2D tensor")
        if velocity.shape[0] == self.nz and velocity.shape[1] == self.nx:
            if self.nx == self.nz:
                warnings.warn("Square tensor: assuming shape is (nz, nx)")
            return velocity.transpose(0, 1).to(torch.float)
        if velocity.shape[0] == self.nx and velocity.shape[1] == self.nz:
            return velocity.to(torch.float)
        raise ValueError(f"v must have shape ({self.nz}, {self.nx}) or ({self.nx}, {self.nz})")

    def forward(self, velocity: torch.Tensor, sources_location: torch.Tensor = None, receivers_location: torch.Tensor = None) -> torch.Tensor:
        src_loc = (sources_location if sources_location is not None else self._sources_location).to(self.device)
        rcv_loc = (receivers_location if receivers_location is not None else self._receivers_location).to(self.device)
        src_amps = self.source_generator.generate_amplitudes(self.nt, self.dt, self.offset_time, src_loc).to(self.device)

        dw_pml = [self.pml_width, self.pml_width, self.pml_width, self.pml_width] if self.pml_width > 0 else 20
        velocity = self._forward_check(velocity)
        self._compute_vmodel(velocity)

        out = deepwave.scalar(
            v=self._vmodel,
            grid_spacing=self._grid_spacing,
            dt=self.dt,
            source_amplitudes=src_amps,
            source_locations=src_loc,
            receiver_locations=rcv_loc,
            accuracy=self.accuracy_order,
            pml_width=dw_pml,
            pml_freq=self.pml_freq,
            max_vel=self.max_vel,
        )
        return out[-1].permute(0, 2, 1)
