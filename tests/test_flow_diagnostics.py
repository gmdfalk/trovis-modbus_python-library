"""CO1-F13 and sensor diagnostics on a verified 5573 2.33 system 2.1."""

import pytest
from modbus_connection import ModbusTimeoutError
from modbus_connection.mock import MockModbusUnit

from trovis_modbus import (
    Trovis557x,
    TrovisValueValidationError,
    TrovisWriteAccessDisabledError,
    TrovisWriteVerificationError,
)


def controller(unit: MockModbusUnit, **kwargs) -> Trovis557x:
    """Load a 2.1 circuit with two plausible, unconfigured input readings."""
    unit.holding.update({0: 5573, 1: 21, 2: 233, 16: 333, 23: 439, 1033: 15, 1063: 47})
    unit.coil.update({144: True, 1026: False, 1035: True, 1036: False, 1825: False})
    return Trovis557x(unit, model=5573, firmware_reference=233, **kwargs)


async def test_flow_inputs_and_configuration_are_independent(unit: MockModbusUnit):
    device = controller(unit)
    flow = device.flow_diagnostics
    writes = []
    unit.on_write(writes.append)
    assert not flow.available
    await device.async_update()
    assert flow.available
    # Values from existing blocks must not add another request.
    for address in (16, 23, 1033, 1063):
        assert (
            sum(
                e.register_type == "holding"
                and e.address <= address < e.address + e.count
                for e in unit.read_events
            )
            == 1
        )
    assert flow.three_point_control_enabled is True
    assert flow.opening_damping_enabled is False
    assert flow.max_control_deviation == pytest.approx(4.7)
    assert flow.return_sensor_enabled is False
    assert flow.return_temperature == pytest.approx(33.3)
    assert flow.return_limit_factor == pytest.approx(1.5)
    assert flow.return_limit_p_only is True
    assert flow.second_storage_sensor_enabled is False
    assert flow.second_storage_temperature == pytest.approx(43.9)
    assert writes == []
    unit.holding.update({16: 0x7FFF, 23: 0x8000, 1033: 0, 1063: 101})
    await device.async_update()
    assert flow.return_temperature is None
    assert flow.second_storage_temperature is None
    assert flow.return_limit_factor is None
    assert flow.max_control_deviation is None


@pytest.mark.parametrize(("address", "raw"), [(0, 5578), (1, 22), (2, 234)])
async def test_profile_loss_stops_optional_reads(unit, address, raw):
    device = controller(unit)
    await device.async_update()
    unit.holding[address] = raw
    unit.read_events.clear()
    await device.async_update()
    assert not device.flow_diagnostics.available
    assert device.flow_diagnostics.opening_damping_enabled is None
    assert device.flow_diagnostics.second_storage_temperature is None
    assert not any(e.address == 1063 and e.count == 1 for e in unit.read_events)


async def test_flow_writes_use_an_existing_grant_and_exact_readback(unit):
    device = controller(unit)
    await device.async_update()
    flow = device.flow_diagnostics
    writes = []
    unit.on_write(writes.append)
    with pytest.raises(TrovisWriteAccessDisabledError):
        await flow.async_write_datapoint("max_control_deviation", 6.3)
    assert writes == []
    await device.async_enable_writing()
    writes.clear()
    assert await flow.async_write_datapoint("max_control_deviation", 6.3)
    assert flow.max_control_deviation == pytest.approx(6.3)
    assert not unit.coil[1036]
    assert await flow.async_write_datapoint("opening_damping_enabled", True)
    assert flow.opening_damping_enabled is True
    assert [(e.address, e.function_code) for e in writes] == [
        (144, 6),
        (1063, 6),
        (144, 6),
        (1036, 5),
    ]
    assert unit.holding[1063] == 63


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_control_deviation", 1.9),
        ("max_control_deviation", 10.1),
        ("max_control_deviation", 5.05),
        ("max_control_deviation", "4"),
        ("max_control_deviation", float("nan")),
        ("max_control_deviation", float("inf")),
        ("opening_damping_enabled", 1),
        ("return_sensor_enabled", True),
        ("second_storage_sensor_enabled", True),
        ("return_limit_factor", 1.0),
        ("return_limit_p_only", False),
        ("mode", 1),
    ],
)
async def test_reject_invalid_commands_before_access_refresh(unit, field, value):
    device = controller(unit)
    await device.async_update()
    await device.async_enable_writing()
    writes = []
    unit.on_write(writes.append)
    with pytest.raises(TrovisValueValidationError):
        await device.flow_diagnostics.async_write_datapoint(field, value)
    assert writes == []


@pytest.mark.parametrize("changed", ["model", "system", "firmware", "three_point"])
@pytest.mark.parametrize(
    ("field", "value"),
    [("max_control_deviation", 6.3), ("opening_damping_enabled", True)],
)
async def test_prerequisites_are_checked_before_access_refresh(
    unit, changed, field, value
):
    device = controller(unit)
    await device.async_update()
    await device.async_enable_writing()
    if changed == "three_point":
        unit.coil[1035] = False
    else:
        unit.holding[("model", "system", "firmware").index(changed)] += 1
    writes = []
    unit.on_write(writes.append)
    with pytest.raises(TrovisValueValidationError):
        await device.flow_diagnostics.async_write_datapoint(field, value)
    assert writes == []


async def test_no_retry_after_controller_ignores_damping_write(unit):
    device = controller(unit)
    await device.async_update()
    await device.async_enable_writing()
    writes = []
    unit.on_write(writes.append)
    unit.on_write(lambda event: unit.coil.update({1036: False}))
    with pytest.raises(TrovisWriteVerificationError):
        await device.flow_diagnostics.async_write_datapoint(
            "opening_damping_enabled", True
        )
    assert [w.address for w in writes] == [144, 1036]
    assert device.flow_diagnostics.opening_damping_enabled is False


async def test_diagnostics_respect_exclusions(unit):
    hrs = {16, 23, 1033, 1063}
    cls = {144, 1026, 1035, 1036, 1825}
    device = controller(unit, excluded_registers=hrs, excluded_coils=cls)
    await device.async_update()
    await device.async_enable_writing()
    with pytest.raises(TrovisValueValidationError):
        await device.flow_diagnostics.write("opening_damping_enabled", True)
    for event in unit.read_events:
        excluded = hrs if event.register_type == "holding" else cls
        assert excluded.isdisjoint(range(event.address, event.address + event.count))


@pytest.mark.parametrize(
    ("model", "reference"), [(55731, 233), (5578, 233), (5573, None), (5573, 234)]
)
async def test_no_unknown_profiles(unit, model, reference):
    controller(unit)
    device = Trovis557x(unit, model=model, firmware_reference=reference)
    await device.async_update()
    assert not device.flow_diagnostics.available
    assert device.flow_diagnostics.readable_field_names == frozenset()


async def test_optional_poll_failure_clears_previous_result(unit):
    device = controller(unit)
    await device.async_update()
    unit.fail_read(144, ModbusTimeoutError(), register_type="coil")
    await device.async_update()
    assert device.flow_diagnostics.return_limit_p_only is None
    assert device.flow_diagnostics.opening_damping_enabled is False
    unit.fail_read(0, ModbusTimeoutError())
    with pytest.raises(ModbusTimeoutError):
        await device.async_update()
    assert not device.flow_diagnostics.available
    assert device.flow_diagnostics.second_storage_temperature is None


async def test_recheck_three_point_after_access_refresh(unit):
    device = controller(unit)
    await device.async_update()
    await device.async_enable_writing()
    writes = []
    unit.on_write(writes.append)
    unit.on_write(lambda event: unit.coil.update({1035: False}))
    with pytest.raises(TrovisValueValidationError):
        await device.flow_diagnostics.write("opening_damping_enabled", True)
    assert [w.address for w in writes] == [144]


async def test_failed_verification_clears_previous_value(unit):
    device = controller(unit)
    await device.async_update()
    await device.async_enable_writing()
    writes = []
    unit.on_write(writes.append)
    unit.on_write(lambda event: unit.fail_read(1063, ModbusTimeoutError()))
    with pytest.raises(TrovisWriteVerificationError):
        await device.flow_diagnostics.write("max_control_deviation", 6.0)
    assert [w.address for w in writes] == [144, 1063]
    assert device.flow_diagnostics.max_control_deviation is None


async def test_invalid_readback_does_not_replace_valid_value(unit):
    device = controller(unit)
    await device.async_update()
    await device.async_enable_writing()
    unit.on_write(lambda event: unit.holding.update({1063: 0x7FFF}))
    with pytest.raises(TrovisWriteVerificationError):
        await device.flow_diagnostics.write("max_control_deviation", 6.0)
    assert device.flow_diagnostics.max_control_deviation is None


async def test_normal_poll_listeners_still_receive_current_values(unit):
    device = controller(unit)
    received = []
    device.sensors.add_update_listener(lambda: received.append(device.sensors.vf1))
    unit.holding[12] = 411
    await device.async_update()
    unit.holding[12] = 450
    await device.async_update()
    assert received == pytest.approx([41.1, 45])
