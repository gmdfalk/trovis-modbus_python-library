"""RK1 opening damping and physical input diagnostics on the 5573."""

from __future__ import annotations

from typing import TYPE_CHECKING

from modbus_connection import ModbusError, ModbusTimeoutError

from .addresses import AddressRanges, register_address
from .data_model import (
    DEFAULT_WRITE_ACCESS_CODE,
    WRITE_ACCESS_REGISTER,
    TrovisComponent,
    async_ensure_writing_enabled,
    coil,
    gauge,
)
from .exceptions import (
    TrovisValueValidationError,
    TrovisWriteAccessDisabledError,
    TrovisWriteVerificationError,
)

if TYPE_CHECKING:
    from .trovis import Trovis557x


class FlowDiagnostics(TrovisComponent):
    """Only poll these optional points after confirming the hydraulic profile."""

    opening_damping_enabled = coil(1037, writable=True, description="CO1-F13")
    max_control_deviation = gauge(
        41064,
        0.1,
        signed=False,
        writable=True,
        min_value=2,
        max_value=10,
        raw_min=20,
        raw_max=100,
        digits=1,
        step=0.1,
        unit="K",
        description="Maximale Regelabweichung beim Öffnen (CO1-F13)",
    )
    return_sensor_enabled = coil(1027, description="RüF1 (CO1-F03)")
    return_limit_factor = gauge(
        41034,
        0.1,
        signed=False,
        min_value=0.1,
        max_value=10,
        raw_min=1,
        raw_max=100,
        digits=1,
        description="Begrenzungsfaktor Rücklauf (CO1-F03)",
    )
    return_limit_p_only = coil(145, description="P-Begrenzung Rücklauf (CO5-F16)")
    second_storage_sensor_enabled = coil(1826, description="SF2 (CO4-F02)")

    def __init__(
        self, device: Trovis557x, registers: AddressRanges, coils: AddressRanges
    ) -> None:
        super().__init__(device._unit)
        self._device = device
        self.available = False
        if device.model == 5573 and device.firmware_reference == 233:
            self.configure_readable_ranges(registers, coils)
        else:
            self.configure_readable_ranges((), ())

    def invalidate(self) -> None:
        """Never reuse an earlier profile or partially read optional values."""
        self.available = False
        self._values.clear()
        self._bits.clear()

    def _check_bounds(self, field: str) -> None:
        limits = self.require_metadata_for(field).number
        value = self._values.get(field)
        if (
            value is not None
            and limits
            and (
                (limits.min_value is not None and value < limits.min_value)
                or (limits.max_value is not None and value > limits.max_value)
            )
        ):
            self._values[field] = None

    async def async_update(
        self,
        *,
        notify: bool = True,
        raw: dict[str, dict[int, int | bool]] | None = None,
    ) -> None:
        """Reuse the normal poll and request only missing points individually."""
        self.invalidate()
        info = self._device.info
        if not self.readable_field_names or (
            info.model_code,
            info.system_code,
            info.firmware_version,
        ) != (5573, 2.1, "2.33"):
            return
        for field in sorted(self.readable_field_names):
            resolved = self._resolved_field(field)
            block = raw.get(resolved.space, {}) if raw is not None else {}
            if resolved.address in block:
                cache = self._values if resolved.space == "holding" else self._bits
                cache[field] = resolved.field.decode([block[resolved.address]])
            else:
                try:
                    await self._read_datapoint_now(field)
                except ModbusError:
                    continue
            self._check_bounds(field)
        self.available = True
        if notify:
            self.notify()

    @property
    def three_point_control_enabled(self) -> bool | None:
        """CO1-F12 is already read by the heating circuit."""
        return self._device.rk1.three_point_control_enabled if self.available else None

    def _temperature(self, value: float | None) -> float | None:
        """Input values do not establish which sensor the controller uses."""
        return (
            value
            if self.available and value is not None and -40 <= value <= 160
            else None
        )

    @property
    def return_temperature(self) -> float | None:
        return self._temperature(self._device.sensors.ruef1)

    @property
    def second_storage_temperature(self) -> float | None:
        return self._temperature(self._device.sensors.sf2)

    def _require_grant(self) -> None:
        if not self._device.writing_enabled:
            raise TrovisWriteAccessDisabledError("TROVIS write access is disabled")

    async def _check_profile(self) -> None:
        """Confirm the actual device and CO1-F12 before any write."""
        self._require_grant()
        if (
            not self.available
            or self.three_point_control_enabled is not True
            or not self._device.excluded_registers.isdisjoint(
                {0, 1, 2, register_address(WRITE_ACCESS_REGISTER)}
            )
        ):
            raise TrovisValueValidationError("Opening damping is unavailable")
        identity = await self._unit.read_holding_registers(0, 3)
        if tuple(identity) != (5573, 21, 233):
            self.invalidate()
            raise TrovisValueValidationError("TROVIS profile changed")
        enabled, _ = await self._device.rk1._read_datapoint_now(
            "three_point_control_enabled"
        )
        if enabled is not True:
            raise TrovisValueValidationError("Three-point control is disabled")
        self._require_grant()

    async def write(self, field: str, value: object) -> None:
        """Direct callers must satisfy the same conditions as entity writes."""
        await self.async_write_datapoint(field, value)

    async def async_write_datapoint(
        self, field: str, value: object, *, access_code: int = DEFAULT_WRITE_ACCESS_CODE
    ) -> bool:
        """Refresh an existing grant, then write one setting and verify it once."""
        if field == "opening_damping_enabled":
            valid = isinstance(value, bool)
        elif field == "max_control_deviation":
            valid = (
                type(value) in (int, float)
                and 2 <= value <= 10
                and round(value, 1) == value
            )
        else:
            valid = False
        if (
            not valid
            or not self.is_field_readable(field)
            or getattr(self, field) is None
        ):
            raise TrovisValueValidationError("Invalid or unavailable CO1-F13 setting")

        await self._check_profile()
        await async_ensure_writing_enabled(self._unit, access_code)
        await self._check_profile()
        # Do not advertise a stale setting if dispatch or verification fails.
        self._values.pop(field, None)
        self._bits.pop(field, None)
        try:
            await super().write(field, value)
        except ModbusTimeoutError:
            # Lost acknowledgement: reconcile the target without repeating it.
            pass
        try:
            verified = await self._verify_written_datapoint(field, value)
        except ModbusError as exc:
            raise TrovisWriteVerificationError("CO1-F13 readback failed") from exc
        self._check_bounds(field)
        if not verified:
            raise TrovisWriteVerificationError("CO1-F13 readback mismatch")
        return True
