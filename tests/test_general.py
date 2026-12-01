from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest

from occultations.core.general import run


# Function to build the settings for each test
def make_settings(bodies=None, observers=None):
  return {
    "body": {"id": bodies or ["Ceres"]},
    "epoch": {
      "start": "2026-09-09 00:00:00",
      "stop": "2026-09-09 01:00:00",
    },
    "database": "example_database",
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

# Function to mock all external functions in the main function run
def run_with_mocks(settings, callback=None, verbose=False, events=None):
  
  # Default prediction events
  if events is None:
    events = [
      {"Epoch": "2026-09-09 00:10:00"},
      {"Epoch": "2026-09-09 00:40:00"},
    ]
  
  # Mock topocentric prediction table
  topo_pred = FakePredictionTable(events)
  
  # Mock geocentric prediction rows
  n_events = len(events) * len(settings["body"]["id"]) * len(settings["observer"])
  geo_rows = [MagicMock() for _ in range(n_events)]
  
  # Mock uncertainty values
  cross = SimpleNamespace(value=3)
  along = MagicMock()
  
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
      return_value=topo_pred,
    ) as mock_pred,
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
    "geo_pred": mock_geo_pred,
    "unc": mock_unc,
    "serializer": mock_serializer,
    "topo_pred": topo_pred,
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
    
# Function to test the arguments of every call
def test_run_calls():
  settings = make_settings()
  mocks = run_with_mocks(settings)
  
  # get_eph
  mocks["eph"].assert_called_with(
    body="Ceres", 
    epoch=settings["epoch"],
    database=settings["database"],
    obs="500",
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
    ),
    call(
      body_id="Ceres",
      pred_row=mocks["events"][1],
      database=settings["database"],
      observer="500",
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
      observer="500",
    ),
    call(
      body_id="Ceres",
      pred_row=mocks["events"][1],
      database=settings["database"],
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