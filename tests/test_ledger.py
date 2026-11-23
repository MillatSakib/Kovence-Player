"""Unit tests for CoverageLedger: interval merging, gap computation, full coverage."""

from livedub.dub.ledger import CoverageLedger, Interval


def test_coverage_ledger_merging():
    ledger = CoverageLedger(tolerance=0.5)
    ledger.add_interval(0.0, 20.0)
    ledger.add_interval(40.0, 60.0)
    assert len(ledger.get_covered_intervals()) == 2

    # Add the bridge gap [20.0, 40.0] -> should merge into single [0.0, 60.0]
    ledger.add_interval(20.0, 40.0)
    intervals = ledger.get_covered_intervals()
    assert len(intervals) == 1
    assert intervals[0].start == 0.0
    assert intervals[0].end == 60.0


def test_unrendered_gaps_computation():
    ledger = CoverageLedger(tolerance=0.5)
    ledger.add_interval(60.0, 150.0)
    ledger.add_interval(300.0, 420.0)

    total_duration = 900.0
    gaps = ledger.get_unrendered_gaps(total_duration, min_gap_s=1.0)
    assert len(gaps) == 3
    assert gaps[0] == Interval(0.0, 60.0)
    assert gaps[1] == Interval(150.0, 300.0)
    assert gaps[2] == Interval(420.0, 900.0)

    # Next gap to fill should be earliest (0.0 to 60.0)
    assert ledger.next_gap_to_fill(current_playhead=350.0, total_duration=total_duration) == Interval(0.0, 60.0)


def test_coverage_ratio_and_fully_covered():
    ledger = CoverageLedger(tolerance=0.5)
    assert ledger.is_fully_covered(100.0) is False

    ledger.add_interval(0.0, 50.0)
    assert ledger.get_coverage_ratio(100.0) == 0.5
    assert ledger.is_fully_covered(100.0) is False

    ledger.add_interval(50.0, 100.0)
    assert ledger.get_coverage_ratio(100.0) == 1.0
    assert ledger.is_fully_covered(100.0) is True


def test_is_covered_lookup():
    ledger = CoverageLedger(tolerance=0.5)
    ledger.add_interval(10.0, 35.0)

    assert ledger.is_covered(10.0, 35.0) is True
    assert ledger.is_covered(15.0, 30.0) is True
    assert ledger.is_covered(5.0, 20.0) is False
    assert ledger.is_covered(30.0, 40.0) is False
