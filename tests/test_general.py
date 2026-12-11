from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import astropy.units as u
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord
from astropy.time import Time

from occultations.core.general import build_csv, run


# Function to build the settings for each test
def make_settings(bodies=None, observers=None):
  return {
    "body": {"id": bodies or ["Ceres"]},
    "epoch": {
      "start": "2026-09-09 00:00:00",
      "stop": "2026-09-09 01:00:00",
    },
    "database": "example_database",
    "star_catalog": "example_catalog",
    "ADS_key": "1234567890",
    "observer": observers or ["500"],
    "limit_magnitude": "example_limit_magnitude",
  }
  
# Class to simulate a prediction table
class FakePredictionTable:
  def __init__(self, rows):
    self.rows = rows
  def __len__(self):
    return len(self.rows)
  def __iter__(self):
    return iter(self.rows)
  def __getitem__(self, key):
    if isinstance(key, str):
      return [row[key] for row in self.rows]
    return self.rows[key]
  
# Class to simulate epoch object
class FakeEpoch:
  def __init__(self, value, jyear_str):
    self.value = value
    self.jyear_str = jyear_str
  
  def __str__(self):
    return self.value

# Function to mock all external functions in the main function run
def run_with_mocks(settings, callback=None, verbose=False, events=None):
  
  # Default prediction events
  if events is None:
    events = [
      {"Epoch": FakeEpoch("2026-09-09 00:10:00", "2026.688")},
      {"Epoch": FakeEpoch("2026-09-09 00:40:00", "2026.690")},
    ]
  
  # Mock topocentric prediction table
  topo_pred = FakePredictionTable(events)
  
  # Mock reference center
  reference_center = MagicMock()
  
  # Mock geocentric prediction rows
  n_events = len(events) * len(settings["body"]["id"]) * len(settings["observer"])
  geo_rows = [MagicMock() for _ in range(n_events)]
  
  # Mock uncertainty values
  cross = SimpleNamespace(value=3)
  along = MagicMock()
  
  # Mock CSV dataframe
  csv_data = MagicMock()
  
  # Apply mocks and run the main function with mocks
  with (
    patch(
      "occultations.core.general.get_eph",
      return_value="fake_eph",
    ) as mock_eph,
    patch(
      "occultations.core.general.EphemTable",
    ) as mock_table,
    patch(
      "occultations.core.general.Body",
    ) as mock_body,
    patch(
      "occultations.core.general.handle_diameter",
      return_value=100,
    ) as mock_diameter,
    patch(
      "occultations.core.general.get_topocentric_predictions",
      return_value=(topo_pred, reference_center),
    ) as mock_pred,
    patch(
      "occultations.core.general.build_csv",
      return_value=csv_data,
    ) as mock_csv,
    patch(
      "occultations.core.general.get_geocentric_prediction",
      side_effect=geo_rows,
    ) as mock_geo_pred,
    patch(
      "occultations.core.general.get_unc",
      return_value=(cross, along),
    ) as mock_unc,
    patch(
      "occultations.core.general.prediction_table_to_dict",
      return_value={"fake": "serialized prediction"},
    ) as mock_serializer,
  ):
    run(settings, prediction_callback=callback, verbose=verbose)
    
  # Return all data in an organized dictionary
  return {
    "eph": mock_eph,
    "table": mock_table,
    "body": mock_body,
    "diameter": mock_diameter,
    "pred": mock_pred,
    "csv": mock_csv,
    "csv_data": csv_data,
    "geo_pred": mock_geo_pred,
    "unc": mock_unc,
    "serializer": mock_serializer,
    "topo_pred": topo_pred,
    "reference_center": reference_center,
    "events": events,
    "geo_rows": geo_rows,
    "cross": cross,
    "along": along,
  }
  
# Test the run function with various combinations of bodies and observers
@pytest.mark.parametrize(
  ("bodies", "observers", "expected_calls"),
  [
    # Single body, single observer
    (["Ceres"], ["500"], 1),
    
    # Multiple bodies, single observer
    (["Ceres", "Phoebe", "Arrokoth"], ["500"], 3),
    
    # Single body, multiple observers
    (["Ceres"], ["500", "W84", "G96"], 3),
    
    # Multiple bodies, multiple observers
    (["Ceres", "Phoebe", "Arrokoth"], ["500", "W84", "G96"], 9),
  ],
)
def test_run_with_various_bodies_and_observers(bodies, observers, expected_calls):
  
  # Create fake settings for testing
  settings = make_settings(bodies, observers)
  
  # Apply mocks and run the main function with mocks
  mocks = run_with_mocks(settings)
  
  # Check call counts
  for name in ("body", "diameter", "eph", "table", "pred"):
    assert mocks[name].call_count == expected_calls
  assert mocks["geo_pred"].call_count == expected_calls * 2
  assert mocks["unc"].call_count == expected_calls * 2
  assert mocks['csv'].call_count == expected_calls * 2
  assert mocks["csv_data"].to_csv.call_count == expected_calls * 2
    
# Function to test the arguments of every call
def test_run_calls():
  settings = make_settings()
  mocks = run_with_mocks(settings)
  
  # get_eph
  mocks["eph"].assert_called_with(
    body="Ceres", 
    epoch=settings["epoch"],
    database=settings["database"],
    obs_id="500",
    verbose=False,
  )
  
  # EphemTable
  mocks["table"].assert_called_with(
    table="fake_eph", 
    name="Ceres",
  )
  
  # Body
  mocks["body"].assert_called_with("Ceres")
  
  # handle_diameter
  mocks["diameter"].assert_called_with(
    body=mocks["body"].return_value, 
    token=settings["ADS_key"],
  )
  
  # get_topocentric_predictions
  mocks["pred"].assert_called_with(
    eph=mocks["table"].return_value,
    epoch=settings["epoch"],
    obs="500",
    diameter=100,
    limit_magnitude=settings["limit_magnitude"],
    verbose=False,
  )
  
  # build_csv
  mocks['csv'].assert_has_calls([
    call(mocks["events"][0], mocks["reference_center"], 100),
    call(mocks['events'][1], mocks["reference_center"], 100)
  ])
  
  # CSV saving
  mocks["csv_data"].to_csv.assert_has_calls([
    call(
      "output/Ceres-500-2026.688.csv",
      index=False,
      encoding="utf-8-sig",
    ),
    call(
      "output/Ceres-500-2026.690.csv",
      index=False,
      encoding="utf-8-sig",
    ),
  ])
  
  # get_geocentric_prediction
  mocks["geo_pred"].assert_has_calls([
    call(
      body_id="Ceres",
      event_row=mocks["events"][0],
      diameter=100,
      settings=settings,
      verbose=False,
    ),
    call(
      body_id="Ceres",
      event_row=mocks["events"][1],
      diameter=100,
      settings=settings,
      verbose=False,
    ),
  ])
  
  # get_unc
  mocks["unc"].assert_has_calls([
    call(
      body_id="Ceres",
      pred_row=mocks["events"][0],
      database=settings["database"],
      observer="500",
      star_catalog=settings["star_catalog"],
    ),
    call(
      body_id="Ceres",
      pred_row=mocks["events"][1],
      database=settings["database"],
      observer="500",
      star_catalog=settings["star_catalog"],
    ),
  ])
  
  # Occultation map generation
  for geo_row in mocks["geo_rows"]:
    
    # The names of the files must start the same
    nameing = geo_row.plot_occ_map.call_args.kwargs["nameimg"]
    assert nameing.startswith("Ceres-500-")
    
    # Verify it is called once with the following arguments
    geo_row.plot_occ_map.assert_called_once_with(
    path="output/",
    nameimg=nameing,
    error=3,
    mapstyle=2,
    ercolor="red",
  )
  
# Test prediction callback not getting called when none is provided
def test_run_no_callback():
  settings = make_settings()
  mocks = run_with_mocks(settings, callback=None)
  
  # Ensure the serializer was not called
  mocks["serializer"].assert_not_called()
  
# Test prediction callback getting called when provided
def test_run_with_callback():
  settings = make_settings()
  
  # Create a mock callback
  callback = MagicMock()
  
  # Run with the mock callback
  mocks = run_with_mocks(settings, callback=callback)
  
  # Ensure the serializer was called
  mocks["serializer"].assert_called_once_with(
    pred=mocks["topo_pred"],
    body="Ceres",
    obs="500",
  )
  
  # Ensure the callback was called with the serialized prediction
  callback.assert_called_once_with({
    "data": {"fake": "serialized prediction"},
    "table": mocks["topo_pred"],
  })
  
# Ensure it is called for each body and observer
def test_run_callback_multiple_calls():
  
  # Create settings with multiple observers and bodies
  settings = make_settings(
    bodies=["Ceres", "Phoebe"], 
    observers=["500", "W84"]
  )
  
  # Create a mock callback
  callback = MagicMock()
  
  # Run with the mock callback
  mocks = run_with_mocks(settings, callback=callback)
  
  # The callback must be called 4 times
  assert callback.call_count == 4
  assert mocks["serializer"].call_count == 4
  
  # Verify arguments
  mocks["serializer"].assert_has_calls([
    call(
      pred=mocks["topo_pred"],
      body="Ceres",
      obs="500",
    ),
    call(
      pred=mocks["topo_pred"],
      body="Phoebe",
      obs="500",
    ),
    call(
      pred=mocks["topo_pred"],
      body="Ceres",
      obs="W84",
    ),
    call(
      pred=mocks["topo_pred"],
      body="Phoebe",
      obs="W84",
    ),
  ])
  
# Function to test processing multiple events
def test_run_processes_each_topocentric_event():
  settings = make_settings()
  
  mocks = run_with_mocks(settings)
  
  # CSV generation must be called twice
  assert mocks["csv"].call_count == 2
  assert mocks["csv_data"].to_csv.call_count == 2
  
  # Geocentric prediction and uncertainty should be called twice
  assert mocks['geo_pred'].call_count == 2
  assert mocks['unc'].call_count == 2
  
  # Verify the arguments of said calls
  
  # Geocentric prediction calls
  mocks['geo_pred'].assert_has_calls([
    call(
      body_id="Ceres",
      event_row=mocks["events"][0],
      diameter=100,
      settings=settings,
      verbose=False,
    ),
    call(
      body_id="Ceres",
      event_row=mocks["events"][1],
      diameter=100,
      settings=settings,
      verbose=False,
    ),
  ])
  
  # Uncertainty calls
  mocks["unc"].assert_has_calls([
    call(
      body_id="Ceres",
      pred_row=mocks["events"][0],
      database=settings["database"],
      star_catalog=settings["star_catalog"],
      observer="500",
    ),
    call(
      body_id="Ceres",
      pred_row=mocks["events"][1],
      database=settings["database"],
      star_catalog=settings["star_catalog"],
      observer="500",
    ),
  ])
  
  # The occultation map generation must be called twice as well with each row
  for geo_row in mocks["geo_rows"]:
    geo_row.plot_occ_map.assert_called_once()
  
  # And the names of their files should be different
  assert mocks["geo_rows"][0].plot_occ_map.call_args.kwargs["nameimg"] != mocks["geo_rows"][1].plot_occ_map.call_args.kwargs["nameimg"]
  
# Test no topocentric predictions case
def test_run_skips_empty_predictions():
  settings = make_settings()
  
  callback = MagicMock()

  mocks = run_with_mocks(settings, callback=callback, events=[])

  # The geocentric prediction and uncertainty functions must not be called here
  mocks["geo_pred"].assert_not_called()
  mocks["unc"].assert_not_called()
  
  # The empty table is still sent to the UI
  mocks["serializer"].assert_called_once_with(
    pred=mocks["topo_pred"],
    body="Ceres",
    obs="500"
  )
  callback.assert_called_once_with({
    "data": {"fake": "serialized prediction"},
    "table": mocks["topo_pred"]
  })
  
# Function to test that the callback function is only called once even with multiple events
def test_run_callback_called_once_for_multiple_events():
  settings = make_settings()
  callback = MagicMock()
  
  mocks = run_with_mocks(settings, callback=callback)
    
  # Callback must be called only once
  callback.assert_called_once_with({
    "data": {"fake": "serialized prediction"},
    "table": mocks["topo_pred"],
  })

# Helper function to make a fake prediction row

# Class to simulate a SORA prediction row
class FakePredictionRow(dict):

  def __init__(self, values, table):
    super().__init__(values)
    self.table = table

# Function to create a fake topocentric prediction row
def make_fake_prediction_row(vel=18.7):

  # Define fake epoch
  epoch = Time("2026-09-09 00:10:00", scale="utc")

  # Define fake star coordinates
  star_coord = SkyCoord(
    ra=120.5 * u.deg,
    dec=-25.3 * u.deg,
    frame="icrs",
  )

  # Define fake body coordinates
  body_coord = SkyCoord(
    ra=120.4 * u.deg,
    dec=-25.2 * u.deg,
    frame="icrs",
  )

  # Create fake prediction data
  data = pd.DataFrame({
    "Epoch": [epoch],
    "G": [12.5],
    "M-G-T": [35.2],
    "S-G-T": [90.4],
    "ICRS Star Coord at Epoch": [star_coord],
    "Geocentric Object Position": [body_coord],
    "C/A": [0.45],
    "P/A": [125.6],
    "Vel": [vel],
    "Dist": [2.35],
    "GaiaDR3 Source ID": [4051506284553476736],
    "long": [-75.6],
    "loct": ["03:25"],
  })

  # Create fake prediction row
  row = FakePredictionRow(
    {
      "Epoch": epoch,
      "ICRS Star Coord at Epoch": star_coord,
      "Geocentric Object Position": body_coord,
      "Vel": vel
    }, 
    table = SimpleNamespace(to_pandas=lambda: data.copy())
  )

  return row, data

# Test build csv
def test_build_csv():
  
  # Create fake prediction row with previous helper function
  row, original_data = make_fake_prediction_row()
  
  # Mock reference center
  reference_center = MagicMock()
  
  # Fake moon illumination
  moonlight = 65.4
  
  # Fake horizontal star coordinates
  star_hor_pos = SimpleNamespace(
    az=SimpleNamespace(deg=145.2),
    alt=SimpleNamespace(deg=32.8)
  )
  
  # Mock external functions during run
  with (
    patch(
      "occultations.core.general.get_moonlight",
      return_value=moonlight,
    ) as mock_moonlight,
    patch(
      "occultations.core.general.radec2altaz",
      return_value=star_hor_pos,
    ) as mock_altaz,
  ):
    output = build_csv(row, reference_center, 100)
    
  # Verify external calls
  mock_moonlight.assert_called_once_with(
    row["Epoch"]
  )
  mock_altaz.assert_called_once_with(
    row["ICRS Star Coord at Epoch"],
    reference_center, 
    row["Epoch"],
  )
  
  # Verify output type
  assert isinstance(output, pd.DataFrame)
  
  # Very that the output has the correct column names as well as the correct order
  expected_columns = [
    "Epoch (UTC)",
    "G (mag)",
    "Moon Illumination (%)",
    "Moon-Star Separation (°)",
    "Sun-Star Separation (°)",
    "Star AZ (°)",
    "Star ALT (°)",
    "Star RA (°)",
    "Star DEC (°)",
    "Maximum Duration (s)",
    "Body RA (°)",
    "Body DEC (°)",
    "C/A (arcsec)",
    "P/A (°)",
    "Shadow Velocity (km/s)",
    "Body Distance (AU)",
    "GaiaDR3 Star ID",
    "Sub-Stellar Longitude (°)",
    "Sub-Stellar Time (hh:mm)",
  ]
  assert output.columns.tolist() == expected_columns
  
  # Output must have one row
  assert len(output) == 1
  
  # Verify moonlight and horizontal coordinates
  assert output["Moon Illumination (%)"].iloc[0] == moonlight
  assert output["Star AZ (°)"].iloc[0] == 145.2
  assert output["Star ALT (°)"].iloc[0] == 32.8
  
  # Verify equatorial coordinates for both the body and the star
  assert output["Star RA (°)"].iloc[0] == pytest.approx(120.5)
  assert output["Star DEC (°)"].iloc[0] == pytest.approx(-25.3)
  assert output["Body RA (°)"].iloc[0] == pytest.approx(120.4)
  assert output["Body DEC (°)"].iloc[0] == pytest.approx(-25.2)
  
  # Verify that the original data is preserved
  assert output["G (mag)"].iloc[0] == 12.5
  assert output["Moon-Star Separation (°)"].iloc[0] == 35.2
  assert output["Sun-Star Separation (°)"].iloc[0] == 90.4
  assert output["C/A (arcsec)"].iloc[0] == 0.45
  assert output["P/A (°)"].iloc[0] == 125.6
  assert output["Shadow Velocity (km/s)"].iloc[0] == 18.7
  assert output["Body Distance (AU)"].iloc[0] == 2.35
  assert output["GaiaDR3 Star ID"].iloc[0] == 4051506284553476736
  assert output["Sub-Stellar Longitude (°)"].iloc[0] == -75.6
  assert output["Sub-Stellar Time (hh:mm)"].iloc[0] == "03:25"
  
  # Verify maximum duration
  assert output["Maximum Duration (s)"].iloc[0] == 100 / 18.7
  
  # Verify original SkyCoord columns are removed
  assert "ICRS Star Coord at Epoch" not in output.columns
  assert "Geocentric Object Position" not in output.columns
  
  # Verify original dataframe was not modified
  assert original_data.columns.tolist() == [
    "Epoch",
    "G",
    "M-G-T",
    "S-G-T",
    "ICRS Star Coord at Epoch",
    "Geocentric Object Position",
    "C/A",
    "P/A",
    "Vel",
    "Dist",
    "GaiaDR3 Source ID",
    "long",
    "loct",
  ]

# Test maximum duration computation
@pytest.mark.parametrize(
  "diameter, velocity, expected_duration",
  [
    (100, 10, 10),
    (100, -10, 10),
    ([50, 100], 10, 5),
    ((50, 100), 10, 5),
  ]
)
def test_maximum_duration(diameter, velocity, expected_duration):
  
  # Create fake prediction row with previous helper function
  row, _ = make_fake_prediction_row(velocity)
  
  # Mock reference center
  reference_center = MagicMock()
  
  # Fake moon illumination
  moonlight = 65.4
  
  # Fake horizontal star coordinates
  star_hor_pos = SimpleNamespace(
    az=SimpleNamespace(deg=145.2),
    alt=SimpleNamespace(deg=32.8)
  )
  
  # Mock external functions during run
  with (
    patch(
      "occultations.core.general.get_moonlight",
      return_value=moonlight,
    ) as mock_moonlight,
    patch(
      "occultations.core.general.radec2altaz",
      return_value=star_hor_pos,
    ) as mock_altaz,
  ):
    output = build_csv(row, reference_center, diameter)

  # Verify external calls
  mock_moonlight.assert_called_once_with(
    row["Epoch"]
  )
  mock_altaz.assert_called_once_with(
    row["ICRS Star Coord at Epoch"],
    reference_center, 
    row["Epoch"],
  )

  # Verify computed maximum duration
  assert output['Maximum Duration (s)'].iloc[0] == expected_duration
  
# Test diameter handling
@pytest.mark.parametrize(
  "diameter, velocity",
  [
    (True, 10),
    ("10", 10),
    ([False, 100], 10),
    (("min", 100), 10)
  ]
)
def test_diameter_error_handling(diameter, velocity):
  
  # Create fake prediction row with previous helper function
  row, _ = make_fake_prediction_row(velocity)
  
  # Mock reference center
  reference_center = MagicMock()
  
  # Fake moon illumination
  moonlight = 65.4
  
  # Fake horizontal star coordinates
  star_hor_pos = SimpleNamespace(
    az=SimpleNamespace(deg=145.2),
    alt=SimpleNamespace(deg=32.8)
  )
  
  # Mock external functions during run
  with (
    patch(
      "occultations.core.general.get_moonlight",
      return_value=moonlight,
    ) as mock_moonlight,
    patch(
      "occultations.core.general.radec2altaz",
      return_value=star_hor_pos,
    ) as mock_altaz,
    pytest.raises(TypeError, match="Diameter must be a list with upper and lower ranges of possible diameters or a value.")
  ):
    build_csv(row, reference_center, diameter)
  
  # External functions must not be called because of error
  mock_moonlight.assert_not_called()
  mock_altaz.assert_not_called()