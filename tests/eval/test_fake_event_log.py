from gpusched.contracts.enums import EventType
from gpusched.contracts.event_log import EventLogWriter, read_event_log
from gpusched.eval.fake_event_log import make_fake_scenario


def test_ic0_fake_event_log_valid(tmp_path):
    jobs, records, _ = make_fake_scenario()

    assert len(jobs) == 3
    assert len(records) == 13

    times = [record.time for record in records]
    assert times == sorted(times)

    defer = next(record for record in records if record.event_type == EventType.DEFER)
    assert defer.job_id == 3
    assert defer.n_g == 0
    assert defer.n_blocked == 0
    assert defer.cpu_ram_blocked_ratio is None

    assert [record.event_type for record in records if record.time == 2.0] == [
        EventType.COMPLETE,
        EventType.SELECT_CLUSTER,
        EventType.ALLOCATE,
    ]

    path = tmp_path / "fake_events.jsonl"
    with EventLogWriter(path) as writer:
        for record in records:
            writer.write(record)

    assert list(read_event_log(path)) == records