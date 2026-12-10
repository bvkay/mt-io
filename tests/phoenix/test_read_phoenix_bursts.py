# -*- coding: utf-8 -*-
"""
Tests for reading every burst of a segmented Phoenix file (td_24k).

The files are written here in the MTU-5C/8A layout: a 128 byte header, then
per burst a 32 byte sub-header (GPS stamp, sample count, counts, min, max,
mean) followed by its float32 samples.
"""

import json
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from mt_metadata.common.mttime import MTime
from mt_timeseries import ChannelTS

from mt_io.phoenix import (
    open_phoenix,
    PhoenixCollection,
    PhoenixReceiverMetadata,
    read_phoenix,
)
from mt_io.phoenix.readers.segmented.decimated_segmented_reader import (
    DecimatedSegmentCollection,
    Segment,
)

RECORDING_ID = 1619493876
FIRST_BURST = 1619493900
N_SAMPLES = 480


def burst_values(k: int, n: int = N_SAMPLES) -> np.ndarray:
    """The samples written for burst `k`, different in every burst."""
    return np.arange(n, dtype=np.float32) + 1000.0 * (k + 1)


def phoenix_header(sample_rate: int, channel: int = 0) -> bytes:
    """The 128 byte header of a file at `sample_rate` Hz."""
    header = bytearray(128)
    struct.pack_into("<BBH", header, 0, 2, 2, 128)
    header[4:12] = b"MTU-5C\x00\x00"
    header[12:20] = b"10128\x00\x00\x00"
    struct.pack_into("<IBIH", header, 20, RECORDING_ID, channel, 1, 360)
    header[52] = 0x08  # electric channel
    struct.pack_into("<HbBIH", header, 59, sample_rate, 0, 4, 64, 0)
    struct.pack_into("<fff", header, 71, 20.0, 10.0, 30.0)
    return bytes(header)


def write_td24k(path: Path, stamps: list, n: int = N_SAMPLES, channel: int = 0):
    """Write a td_24k file with one burst of `n` samples per GPS stamp."""
    body = b""
    for k, stamp in enumerate(stamps):
        values = burst_values(k, n)
        sub = struct.pack(
            "<IIHHfff", stamp, n, 0, 0, values.min(), values.max(), values.mean()
        )
        body += sub.ljust(32, b"\x00") + values.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(phoenix_header(24000, channel) + body)
    return path


def write_td150(path: Path, n: int = 1500, channel: int = 0) -> Path:
    """Write a continuous td_150 file of `n` samples."""
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.arange(n, dtype=np.float32)
    path.write_bytes(phoenix_header(150, channel) + samples.tobytes())
    return path


def write_station(folder: Path, station: str = "MT001") -> Path:
    """Write the recmeta.json a station folder needs."""
    folder.mkdir(parents=True, exist_ok=True)
    channel = {
        "ty": "E",
        "ga": 1,
        "sampleRate": 24000,
        "lp": 10000,
        "length1": 50,
        "length2": 50,
        "pot_p": 1,
        "pot_n": 1,
    }
    recmeta = {
        "instid": "10128",
        "start": "2021-04-27T03:24:36+00:00",
        "stop": "2021-04-27T04:24:36+00:00",
        "receiver_commercial_name": "MTU-5C",
        "receiver_model": "MTU-5C",
        "motherboard": {"mb_fw_ver": "1"},
        "layout": {
            "Station_Name": station,
            "Survey_Name": "TEST",
            "Company_Name": "",
            "Notes": "",
            "Operator": "",
        },
        "channel_map": {"mapping": [{"idx": 0, "tag": "E1"}, {"idx": 7, "tag": "E2"}]},
        "chconfig": {"chans": [dict(channel, tag="E1"), dict(channel, tag="E2")]},
        "timing": {
            "gps_lat": 10.0,
            "gps_lon": 20.0,
            "gps_alt": 30.0,
            "tm_drift": 0.0,
        },
    }
    (folder / "recmeta.json").write_text(json.dumps(recmeta))
    return folder


@pytest.fixture
def two_bursts(tmp_path):
    """A station with one td_24k file of two bursts 30 s apart."""
    station = write_station(tmp_path / "10128_2021-04-27-032436")
    return write_td24k(
        station / "0" / f"10128_{RECORDING_ID:08X}_0_00000001.td_24k",
        [FIRST_BURST, FIRST_BURST + 30],
    )


class TestEveryBurst:
    def test_read_phoenix_returns_every_burst(self, two_bursts):
        """read_phoenix gives a ChannelTS for each burst, at its own stamp"""
        bursts = read_phoenix(two_bursts)
        assert isinstance(bursts, list)
        assert len(bursts) == 2
        for k, ch in enumerate(bursts):
            assert ch.n_samples == N_SAMPLES
            assert ch.sample_rate == 24000
            np.testing.assert_array_equal(ch.ts, burst_values(k))
            assert ch.start == MTime(time_stamp=FIRST_BURST + 30 * k, gps_time=True)
        assert bursts[1].start - bursts[0].start == 30

    def test_to_channel_ts_twice(self, two_bursts):
        """The walk starts at the first burst each time"""
        reader = open_phoenix(two_bursts)
        first = reader.to_channel_ts()
        second = reader.to_channel_ts()
        assert [c.start for c in first] == [c.start for c in second]
        assert len(second) == 2
        collection = DecimatedSegmentCollection(two_bursts)
        assert len(collection.to_channel_ts()) == 2
        assert len(collection.to_channel_ts()) == 2

    def test_metadata_only_steps_over_the_samples(self, two_bursts):
        """A metadata-only walk steps over the samples of every burst"""
        with open(two_bursts, "rb") as stream:
            stream.seek(128)
            segment = Segment(stream)
            segment.read_segment(metadata_only=True)
            assert segment.data is None
            assert stream.tell() == 128 + 32 + 4 * N_SAMPLES

        for reader in (
            open_phoenix(two_bursts),
            DecimatedSegmentCollection(two_bursts),
        ):
            segments = reader.read_segments(metadata_only=True)
            assert [s.gps_time_stamp for s in segments] == [
                MTime(time_stamp=FIRST_BURST + 30 * k, gps_time=True) for k in (0, 1)
            ]
            assert [s.n_samples for s in segments] == [N_SAMPLES, N_SAMPLES]
            assert [s.segment for s in segments] == [0, 1]
            assert all(s.data is None for s in segments)

    def test_short_last_burst_warns(self, two_bursts):
        """A file cut inside a burst gives what is there, with a warning"""
        from loguru import logger

        raw = two_bursts.read_bytes()
        two_bursts.write_bytes(raw[: len(raw) - 4 * 100])
        messages = []
        handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            bursts = read_phoenix(two_bursts)
        finally:
            logger.remove(handler)
        assert [c.n_samples for c in bursts] == [N_SAMPLES, N_SAMPLES - 100]
        assert any("segment 1 holds 380 of 480 samples" in m for m in messages)

    def test_partial_sub_header_at_the_end(self, two_bursts):
        """Bytes after the last burst too few for a sub-header end the walk"""
        two_bursts.write_bytes(two_bursts.read_bytes() + b"\x01" * 10)
        bursts = read_phoenix(two_bursts)
        assert len(bursts) == 2
        for k, ch in enumerate(bursts):
            np.testing.assert_array_equal(ch.ts, burst_values(k))
        for reader in (
            open_phoenix(two_bursts),
            DecimatedSegmentCollection(two_bursts),
        ):
            assert len(reader.read_segments(metadata_only=True)) == 2


def channel_ts_per_burst(reader, segment) -> ChannelTS:
    """A burst's ChannelTS with its metadata and response built for it alone"""
    ch_metadata = reader._update_channel_metadata_from_recmeta()
    ch_metadata.time_period.start = segment.segment_start_time.isoformat()
    ch_metadata.time_period.end = segment.segment_end_time.isoformat()
    return ChannelTS(
        channel_type=ch_metadata.type,
        data=segment.data,
        channel_metadata=ch_metadata,
        run_metadata=reader.run_metadata,
        station_metadata=reader.station_metadata,
        channel_response=reader.get_channel_response(),
    )


class TestMetadataOncePerFile:
    @pytest.fixture
    def three_bursts(self, tmp_path):
        station = write_station(tmp_path / "10128_2021-04-27-032436")
        return write_td24k(
            station / "0" / f"10128_{RECORDING_ID:08X}_0_00000001.td_24k",
            [FIRST_BURST, FIRST_BURST + 30, FIRST_BURST + 60],
        )

    @pytest.mark.parametrize(
        "make_reader", [open_phoenix, DecimatedSegmentCollection], ids=["reader", "collection"]
    )
    def test_built_once_per_file(self, three_bursts, make_reader):
        """The response and the station metadata are built once, not per burst"""
        reader = make_reader(three_bursts)
        cls = type(reader)
        with patch.object(
            cls, "get_channel_response", autospec=True, side_effect=cls.get_channel_response
        ) as response, patch.object(
            cls,
            "_update_station_metadata_from_recmeta",
            autospec=True,
            side_effect=cls._update_station_metadata_from_recmeta,
        ) as station:
            bursts = reader.to_channel_ts()
        assert len(bursts) == 3
        assert response.call_count == 1
        assert station.call_count == 1

    @pytest.mark.parametrize(
        "make_reader", [open_phoenix, DecimatedSegmentCollection], ids=["reader", "collection"]
    )
    def test_same_as_built_per_burst(self, three_bursts, make_reader):
        """Every burst's metadata and response are those built for it alone"""
        reader = make_reader(three_bursts)
        bursts = reader.to_channel_ts()
        segments = reader.read_segments()
        assert len(bursts) == len(segments) == 3
        for ch, segment in zip(bursts, segments):
            expected = channel_ts_per_burst(reader, segment)
            assert ch.channel_metadata.to_dict() == expected.channel_metadata.to_dict()
            assert ch.run_metadata.to_dict() == expected.run_metadata.to_dict()
            assert ch.station_metadata.to_dict() == expected.station_metadata.to_dict()
            assert ch.channel_response == expected.channel_response
            assert ch.channel_response.names == expected.channel_response.names
            np.testing.assert_array_equal(ch.ts, expected.ts)
        starts = [ch.channel_metadata.time_period.start for ch in bursts]
        assert len(set(starts)) == 3

    def test_bursts_hold_their_own_objects(self, three_bursts):
        """A change to one burst's metadata or response leaves the others"""
        bursts = read_phoenix(three_bursts)
        assert bursts[0].channel_response is not bursts[1].channel_response
        assert bursts[0].channel_metadata is not bursts[1].channel_metadata
        bursts[0].channel_response.filters_list[0].name = "changed"
        bursts[0].channel_metadata.filters[0].applied = True
        assert bursts[1].channel_response.filters_list[0].name != "changed"
        assert bursts[1].channel_metadata.filters[0].applied is False


def burst_file(station: Path, channel: int, sequence: int) -> Path:
    """Path of a td_24k file in a station folder."""
    return (
        station
        / str(channel)
        / f"10128_{RECORDING_ID:08X}_{channel}_{sequence:08X}.td_24k"
    )


class TestCollectionBursts:
    def test_one_run_per_burst(self, tmp_path):
        """Every burst of every file is a run, with its file and position"""
        station = write_station(tmp_path / "10128_2021-04-27-032436")
        write_td24k(burst_file(station, 0, 1), [FIRST_BURST, FIRST_BURST + 30])
        write_td24k(burst_file(station, 0, 2), [FIRST_BURST + 60])
        collection = PhoenixCollection(tmp_path)
        assert len(collection.to_dataframe([24000])) == 3
        runs = collection.get_runs([24000])["MT001"]
        assert list(runs) == ["sr24k_0001", "sr24k_0002", "sr24k_0003"]
        for k, run_df in enumerate(runs.values()):
            stamp = MTime(time_stamp=FIRST_BURST + 30 * k, gps_time=True)
            assert list(run_df.component) == ["e1"]
            assert list(run_df.n_samples) == [N_SAMPLES]
            for row in run_df.itertuples():
                assert MTime(time_stamp=row.start) == stamp
                ch = read_phoenix(row.fn)[row.segment]
                assert ch.start == stamp
                np.testing.assert_array_equal(ch.ts, burst_values(row.segment))

    def test_continuous_and_segmented_files(self, tmp_path):
        """A td_150 row leaves the segment column an integer one"""
        station = write_station(tmp_path / "10128_2021-04-27-032436")
        write_td150(station / "0" / f"10128_{RECORDING_ID:08X}_0_00000001.td_150")
        write_td24k(burst_file(station, 0, 1), [FIRST_BURST, FIRST_BURST + 30])
        collection = PhoenixCollection(tmp_path)
        runs = collection.get_runs([150, 24000])["MT001"]
        assert sorted(runs) == ["sr150_0001", "sr24k_0001", "sr24k_0002"]
        for k, run_id in enumerate(("sr24k_0001", "sr24k_0002")):
            stamp = MTime(time_stamp=FIRST_BURST + 30 * k, gps_time=True)
            for row in runs[run_id].itertuples():
                ch = read_phoenix(row.fn)[row.segment]
                assert ch.start == stamp
                np.testing.assert_array_equal(ch.ts, burst_values(k))
        df = collection.to_dataframe([150, 24000])
        assert str(df.segment.dtype) == "Int64"
        assert df[df.sample_rate == 150].segment.isna().all()

    def test_stations_sharing_burst_stamps(self, tmp_path):
        """Run names are given per station, as two stations share slots"""
        for name, stamps in (
            ("MT001", [FIRST_BURST, FIRST_BURST + 30]),
            ("MT002", [FIRST_BURST + 30, FIRST_BURST + 60]),
        ):
            station = write_station(tmp_path / name, station=name)
            for sequence, stamp in enumerate(stamps, 1):
                write_td24k(burst_file(station, 0, sequence), [stamp])
        runs = PhoenixCollection(tmp_path).get_runs([24000])
        for name, first in (("MT001", FIRST_BURST), ("MT002", FIRST_BURST + 30)):
            assert list(runs[name]) == ["sr24k_0001", "sr24k_0002"]
            for k, run_df in enumerate(runs[name].values()):
                assert len(run_df) == 1
                start = MTime(time_stamp=run_df.start.iloc[0])
                assert start == MTime(time_stamp=first + 30 * k, gps_time=True)


class TestInventoryReadsIdsOncePerFolder:
    @staticmethod
    def _counting(name, calls):
        """A property that counts its calls and gives what the original gives"""
        original = getattr(PhoenixReceiverMetadata, name)

        def fget(self):
            calls[name] = calls.get(name, 0) + 1
            return original.fget(self)

        return property(fget)

    def test_ids_read_once_per_folder(self, tmp_path):
        """The station and survey metadata are built once a folder, not a row"""
        for name in ("MT001", "MT002"):
            station = write_station(tmp_path / name, station=name)
            write_td24k(burst_file(station, 0, 1), [FIRST_BURST, FIRST_BURST + 30])
            write_td24k(burst_file(station, 0, 2), [FIRST_BURST + 60])
        calls = {}
        with patch.object(
            PhoenixReceiverMetadata,
            "station_metadata",
            self._counting("station_metadata", calls),
        ), patch.object(
            PhoenixReceiverMetadata,
            "survey_metadata",
            self._counting("survey_metadata", calls),
        ):
            df = PhoenixCollection(tmp_path).to_dataframe([24000])
        assert len(df) == 6
        assert calls == {"station_metadata": 2, "survey_metadata": 2}
        assert sorted(df.station.unique()) == ["MT001", "MT002"]
        assert list(df.survey.unique()) == ["TEST"]
        assert set(df.component) == {"e1"}

    @staticmethod
    def _without_survey_name(folder: Path, holds: str | None) -> Path:
        """A station folder whose recmeta.json has no layout.Survey_Name"""
        write_station(folder, station="MT002")
        recmeta = json.loads((folder / "recmeta.json").read_text())
        del recmeta["layout"]["Survey_Name"]
        (folder / "recmeta.json").write_text(json.dumps(recmeta))
        if holds == "td_24k":
            write_td24k(burst_file(folder, 0, 1), [FIRST_BURST])
        elif holds == "td_150":
            write_td150(folder / "0" / f"10128_{RECORDING_ID:08X}_0_00000001.td_150")
        return folder

    @pytest.mark.parametrize("holds", [None, "td_150"])
    def test_folder_without_rows_needs_no_survey_name(self, tmp_path, holds):
        """A folder with no file of the rates asked for gives no rows and no error"""
        station = write_station(tmp_path / "MT001", station="MT001")
        write_td24k(burst_file(station, 0, 1), [FIRST_BURST, FIRST_BURST + 30])
        self._without_survey_name(tmp_path / "MT002", holds)
        df = PhoenixCollection(tmp_path).to_dataframe([24000])
        assert len(df) == 2
        assert list(df.station.unique()) == ["MT001"]
        assert list(df.survey.unique()) == ["TEST"]

    def test_folder_with_rows_needs_a_survey_name(self, tmp_path):
        """A folder with a file of the rates asked for still needs a survey name"""
        station = write_station(tmp_path / "MT001", station="MT001")
        write_td24k(burst_file(station, 0, 1), [FIRST_BURST, FIRST_BURST + 30])
        self._without_survey_name(tmp_path / "MT002", "td_24k")
        with pytest.raises(AttributeError, match="Survey_Name"):
            PhoenixCollection(tmp_path).to_dataframe([24000])


def burst_inventory(n_bursts: int) -> pd.DataFrame:
    """An inventory of two stations, two channels and `n_bursts` bursts each"""
    t0 = pd.Timestamp("2021-04-27T03:25:00+00:00")
    rows = [
        dict(
            station=station,
            sample_rate=24000,
            component=component,
            start=t0 + pd.Timedelta(seconds=30 * k),
            fn=f"{station}_{k // 12}.td_24k",
            segment=k % 12,
            run=(None,),
        )
        for station in ("MT001", "MT002")
        for k in range(n_bursts)
        for component in ("e1", "h1")
    ]
    return pd.DataFrame(rows)


class FullLengthComparisons:
    """Count the comparisons made over a whole frame of `n_rows` rows"""

    def __init__(self, n_rows: int):
        self.n_rows = n_rows
        self.count = 0
        self._original = pd.Series.__eq__

    def __enter__(self):
        def counted(series, other):
            if len(series) == self.n_rows:
                self.count += 1
            return self._original(series, other)

        self._patch = patch.object(pd.Series, "__eq__", counted)
        self._patch.start()
        return self

    def __exit__(self, *args):
        self._patch.stop()


class TestRunsInOnePass:
    def test_assign_run_names_names(self):
        """Each burst start of a station is a run, numbered in order"""
        df = burst_inventory(3)
        result = PhoenixCollection().assign_run_names(df)
        for station in ("MT001", "MT002"):
            sdf = result[result.station == station]
            assert list(sdf.run) == [
                "sr24k_0001",
                "sr24k_0001",
                "sr24k_0002",
                "sr24k_0002",
                "sr24k_0003",
                "sr24k_0003",
            ]

    def test_assign_run_names_unnamed_without_start(self):
        """A row without a start is left unnamed and keeps its number"""
        df = burst_inventory(3)
        df.loc[2:3, "start"] = pd.NaT
        result = PhoenixCollection().assign_run_names(df)
        assert list(result.run[:6]) == [
            "sr24k_0001",
            "sr24k_0001",
            (None,),
            (None,),
            "sr24k_0003",
            "sr24k_0003",
        ]

    def test_assign_run_names_repeated_index(self):
        """Two inventories joined without a new index are named as each alone"""
        first = burst_inventory(3)
        second = burst_inventory(2)
        second["station"] = second.station.str.replace("MT", "MX")
        df = pd.concat([first, second])
        pc = PhoenixCollection()
        result = pc.assign_run_names(df)
        expected = pd.concat([pc.assign_run_names(first), pc.assign_run_names(second)])
        assert list(result.index) == list(df.index)
        assert list(result.station) == list(df.station)
        assert list(result.run) == list(expected.run)
        assert result.run.str.startswith("sr24k_").all()

    @pytest.mark.parametrize("method", ["assign_run_names", "get_runs"])
    def test_whole_frame_filters_do_not_grow_with_runs(self, method):
        """The whole frame is filtered once per station, not once per run"""
        counts = []
        for n_bursts in (5, 40):
            pc = PhoenixCollection()
            df = burst_inventory(n_bursts)
            if method == "get_runs":
                df = pc.assign_run_names(df)
                pc.to_dataframe = lambda **kwargs: df
            with FullLengthComparisons(len(df)) as comparisons:
                if method == "get_runs":
                    runs = pc.get_runs([24000])
                    assert [len(runs[s]) for s in runs] == [n_bursts, n_bursts]
                else:
                    pc.assign_run_names(df)
            counts.append(comparisons.count)
        assert counts[0] == counts[1]

    def test_get_runs_rows(self):
        """A run holds each component's rows at its earliest start, in order"""
        df = pd.DataFrame(
            {
                "station": ["MT001"] * 7,
                "run": ["sr150_0001"] * 5 + ["sr150_0002"] * 2,
                "component": ["h1", "e1", "h1", "e1", "e2", "e1", "h1"],
                "start": pd.to_datetime(
                    [
                        "2019-09-06T01:10:00",
                        "2019-09-06T01:00:00",
                        "2019-09-06T01:00:00",
                        "2019-09-06T01:10:00",
                        "2019-09-06T01:20:00",
                        "2019-09-06T02:00:00",
                        "2019-09-06T02:00:00",
                    ]
                ),
            }
        )
        pc = PhoenixCollection()
        pc.to_dataframe = lambda **kwargs: df
        runs = pc.get_runs([150])["MT001"]
        assert list(runs) == ["sr150_0001", "sr150_0002"]
        assert list(runs["sr150_0001"].index) == [2, 1, 4]
        assert list(runs["sr150_0001"].component) == ["h1", "e1", "e2"]
        assert list(runs["sr150_0002"].index) == [5, 6]


class TestRunOrderPastTheNameWidth:
    def test_runs_past_9999_come_last(self):
        """Run 10000 follows run 9999, as a recording of 3.5 days at 30 s has"""
        names = ["sr24k_0001", "sr150_0001", "sr24k_0002", "sr24k_9999"]
        names += ["sr24k_10000", "sr24k_10001"]
        t0 = pd.Timestamp("2021-04-27T03:25:00+00:00")
        df = pd.DataFrame(
            {
                "station": ["MT001"] * len(names),
                "run": names,
                "component": ["e1"] * len(names),
                "start": [t0 + pd.Timedelta(seconds=30 * k) for k in range(len(names))],
            }
        )
        pc = PhoenixCollection()
        pc.to_dataframe = lambda **kwargs: df
        assert list(pc.get_runs([150, 24000])["MT001"]) == names


class TestCountPastTheEnd:
    @staticmethod
    def _cut(path: Path, count: int = 1121984524, keep: int = 300) -> Path:
        """Give the second burst a count past the end and cut its samples"""
        raw = bytearray(path.read_bytes())
        second = 128 + 32 + 4 * N_SAMPLES
        struct.pack_into("<I", raw, second + 4, count)
        path.write_bytes(bytes(raw[: second + 32 + 4 * keep]))
        return path

    def test_read_gives_the_samples_present(self, two_bursts):
        """The cut burst holds the samples the file has, with a warning"""
        from loguru import logger

        self._cut(two_bursts)
        messages = []
        handler = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            bursts = read_phoenix(two_bursts)
        finally:
            logger.remove(handler)
        assert [c.n_samples for c in bursts] == [N_SAMPLES, 300]
        np.testing.assert_array_equal(bursts[1].ts, burst_values(1)[:300])
        assert any("segment 1 holds 300 of 1121984524 samples" in m for m in messages)

    def test_metadata_counts_the_samples_present(self, two_bursts):
        """A metadata walk gives the samples the file holds, not the count"""
        self._cut(two_bursts)
        segments = open_phoenix(two_bursts).read_segments(metadata_only=True)
        assert [s.n_samples for s in segments] == [N_SAMPLES, 300]
        assert segments[1].n_samples_header == 1121984524
        assert segments[1].segment_end_time == segments[1].segment_start_time + (
            300 / 24000
        )

    def test_collection_row_of_the_cut_burst(self, two_bursts):
        """The collection lists the cut burst with the samples it holds"""
        self._cut(two_bursts)
        df = PhoenixCollection(two_bursts.parent.parent).to_dataframe([24000])
        assert list(df.n_samples) == [N_SAMPLES, 300]
        end = MTime(time_stamp=df.end.iloc[1])
        assert end == MTime(time_stamp=FIRST_BURST + 30, gps_time=True) + 300 / 24000


EXTENSION = {30: "td_30", 150: "td_150", 2400: "td_2400", 24000: "td_24k"}


def write_burst_file(station: Path, rate: int, stamps: list, n: int) -> Path:
    """Write a segmented file at `rate` with a burst of `n` samples per stamp"""
    path = station / "0" / f"10128_{RECORDING_ID:08X}_0_00000001.{EXTENSION[rate]}"
    body = b""
    for k, stamp in enumerate(stamps):
        values = burst_values(k, n)
        sub = struct.pack(
            "<IIHHfff", stamp, n, 0, 0, values.min(), values.max(), values.mean()
        )
        body += sub.ljust(32, b"\x00") + values.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(phoenix_header(rate) + body)
    return path


def write_continuous_file(station: Path, rate: int, n: int) -> Path:
    """Write a continuous file of `n` samples at `rate`"""
    path = station / "0" / f"10128_{RECORDING_ID:08X}_0_00000001.{EXTENSION[rate]}"
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.arange(n, dtype=np.float32)
    path.write_bytes(phoenix_header(rate) + samples.tobytes())
    return path


# the sampling modes of the EMpower set up: bursts (rate, samples, spacing
# in s, offset from the first stamp in s) over a continuous stream (rate)
MODES = {
    "high": ([(24000, 480, 30, 0)], 150),
    "low": ([(24000, 240, 60, 0)], 150),
    "longterm": ([(24000, 240, 600, 0), (2400, 480, 600, 1)], 30),
    "continuous": ([], 150),
}


class TestSamplingModes:
    @pytest.mark.parametrize("mode", list(MODES))
    def test_runs_follow_the_files(self, tmp_path, mode):
        """Each burst is a run of the length and at the stamp its file gives"""
        bursts, continuous = MODES[mode]
        station = write_station(tmp_path / "10128_2021-04-27-032436")
        for rate, n, spacing, offset in bursts:
            stamps = [FIRST_BURST + offset + spacing * k for k in range(3)]
            write_burst_file(station, rate, stamps, n)
        write_continuous_file(station, continuous, 10 * continuous)
        rates = [continuous] + [rate for rate, *_ in bursts]
        runs = PhoenixCollection(tmp_path).get_runs(rates)["MT001"]
        stem = EXTENSION[continuous].split("_")[-1]
        assert f"sr{stem}_0001" in runs
        assert len(runs) == 1 + 3 * len(bursts)
        for rate, n, spacing, offset in bursts:
            stem = EXTENSION[rate].split("_")[-1]
            names = sorted(name for name in runs if name.startswith(f"sr{stem}_"))
            assert len(names) == 3
            for k, name in enumerate(names):
                row = next(runs[name].itertuples())
                stamp = FIRST_BURST + offset + spacing * k
                assert MTime(time_stamp=row.start) == MTime(
                    time_stamp=stamp, gps_time=True
                )
                assert row.n_samples == n
                ch = read_phoenix(row.fn)[row.segment]
                assert ch.sample_rate == rate
                assert ch.n_samples == n
                np.testing.assert_array_equal(ch.ts, burst_values(k, n))

    def test_longterm_bursts_at_two_rates(self, tmp_path):
        """A td_2400 file reads as bursts, as a td_24k file does"""
        station = write_station(tmp_path / "10128_2021-04-27-032436")
        fn = write_burst_file(station, 2400, [FIRST_BURST, FIRST_BURST + 600], 480)
        bursts = read_phoenix(fn)
        assert [c.n_samples for c in bursts] == [480, 480]
        assert bursts[1].start - bursts[0].start == 600
        assert all(c.sample_rate == 2400 for c in bursts)
