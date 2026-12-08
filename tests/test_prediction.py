from types import SimpleNamespace
from unittest.mock import ANY, patch

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time
from sora.prediction.table import PredictionTable

from occultations.core.prediction import (
  estimate_prediction_args,
  estimate_prediction_step,
  get_geocentric_prediction,
  get_topocentric_predictions,
)


# Function to create fake arguments for prediction
def make_pred_args(eph=None, obs="G37", lim_mag=15.0, diameter=10, epoch=None):
  
  # Default value for eph in tests
  if eph is None:
    eph = [1, 2]
  
  # Default value for epoch in tests
  if epoch is None:
    epoch = {
      "start": "2025-01-01",
      "stop": "2025-01-02",
      "step": "1m"
    }
    
  # Return information in a dictionary
  return {
    "eph": eph,
    "obs": obs,
    "lim_mag": lim_mag,
    "diameter": diameter,
    "epoch": epoch,
    "safety": 0.5
  }

# Function to test radius computation
@pytest.mark.parametrize(
  "diameter, expected_radius, expected_error",
  [
    (20.0, 10.0, None),         # Case float
    (20, 10.0, None),           # Case int
    (True, None, TypeError),    # Case bool
    ((10.0, 20.0), 5.0, None),  # Case tuple
    ([10.0, 20.0], 5.0, None),  # Case list
    ("20", None, TypeError),    # Case error
  ]
)
def test_radius_computation(diameter, expected_radius, expected_error):
  
  # Build args using the specified diameter
  args = make_pred_args(diameter=diameter)
  
  # Run estimate_prediction_args with mocks
  with(
    patch(
      "occultations.core.prediction.Observer",
    ) as mock_obs,
    patch(
      "occultations.core.prediction.estimate_prediction_step",
    ) as mock_step,
  ):
    
    # Case error
    if expected_error is not None:
      with pytest.raises(expected_error):
        estimate_prediction_args(
          diameter=diameter,
          epoch=args["epoch"],
          obs=args["obs"],
          eph=args["eph"]
        )
      
      # The mocked function must not be called because of the error
      mock_obs.assert_not_called()
      mock_step.assert_not_called()
      
    # Case no error
    else:
      radius, _, _, _, _, _, _ = estimate_prediction_args(
        diameter=diameter,
        epoch=args["epoch"],
        obs=args["obs"],
        eph=args["eph"]
      )
      
      # Observer must be called once with code
      mock_obs.assert_called_once_with(code=args["obs"])
      
      # Estimate prediction step must be called once with default eph and computed radius
      mock_step.assert_called_once_with(
        eph=args["eph"],
        radius=expected_radius
      )
      
      # The return value must be the expected radius
      assert radius == expected_radius

# Test start, stop, and divs computation (also sigma, which is always 3)
@pytest.mark.parametrize(
  "epoch, expected_start, expected_stop, expected_divs, expected_error",
  [
    # Working list of UTC dates
    (
      ["2025-01-01", "2025-01-02", "2025-01-03"], 
      Time("2025-01-01"), 
      Time("2025-01-03"), 
      1, None
    ),
    
    # List of UTC dates with different divisions and higher range
    (
      ["2025-01-02", "2025-02-08", "2025-02-10"], 
      Time("2025-01-02"), 
      Time("2025-02-10"), 
      2, None
    ),
    
    # Working list of JD dates
    ([10, 11, 12], 10, 12, 1, None),
    
    # List of JD dates with different divisions and higher range
    ([12, 20, 120], 12, 120, 4, None),
    
    # Working range of dates (1m for 1 minute)
    (
      {
        "start": "2025-01-01",
        "stop": "2025-01-03",
        "step": "1m"
      }, 
      Time("2025-01-01"), 
      Time("2025-01-03"), 
      1, None
    ),
    
    # Range of dates (1min for 1 minute)
    (
      {
        "start": "2025-01-01",
        "stop": "2025-01-03",
        "step": "1min"
      },
      Time("2025-01-01"), 
      Time("2025-01-03"), 
      1, None
    ),
    
    # Range of dates with higher range
    (
      {
        "start": "2025-01-03",
        "stop": "2025-03-16",
        "step": "1h"},
      Time("2025-01-03"),
      Time("2025-03-16"),
      3, None
    ),
    
    # Date as a string
    ("wrong_date", None, None, None, TypeError),
    
    # Date as a list of booleans
    ([True, False, True], None, None, None, TypeError), 
    
    # Date as an empty list
    ([], None, None, None, TypeError),
    
    # Date as a list with both numbers and booleans
    ([10, True, 12], None, None, None, TypeError),
  ]
)
def test_epoch_computation(epoch, expected_start, expected_stop, expected_divs, expected_error):
  
  # Build fake args
  args = make_pred_args(epoch=epoch)
  
  # Run with mocks
  with (
    patch(
      "occultations.core.prediction.Observer",
      return_value="fake_observer",
    ) as mock_obs,
    patch(
      "occultations.core.prediction.estimate_prediction_step",
      return_value=10,
    ) as mock_step
  ):
    # Case error
    if expected_error is not None:
      with pytest.raises(expected_error):
        estimate_prediction_args(
          diameter=args["diameter"],
          epoch=args["epoch"],
          eph=args["eph"],
          obs=args["obs"]
        )
      
      # Mocked functions must not be called because of error
      mock_obs.assert_not_called()
      mock_step.assert_not_called()
    
    # Case no error
    else:
      radius, sigma, start, stop, divs, _, _ = estimate_prediction_args(
        diameter=args["diameter"],
        epoch=args["epoch"],
        eph=args["eph"],
        obs=args["obs"]
      )
      
      # Observer must be called once with code
      mock_obs.assert_called_once_with(code=args["obs"])
      
      # step function must be called with radius and eph
      mock_step.assert_called_once_with(eph=args["eph"], radius=radius)
      
      # Start, stop and divs must be the expected values
      assert start == expected_start
      assert stop == expected_stop
      assert divs == expected_divs
      
      # Sigma is always 3
      assert sigma == 3
      
# Test observer handling
@pytest.mark.parametrize(
  "observer, expected_obs, is_code, expected_error",
  [
    # Observer valid code
    ("G37", "fake_obs", True, None),
    
    # Observer valid int coordinates
    ({"lon": 10, "lat": 10, "elevation": 2}, "fake_obs", False, None),
    
    # Observer None
    (None, 'geocenter', False, None),
    
    # Observer invalid coordinate key
    ({"otherKey": 10, "lon": 10}, "fake_obs", False, TypeError),
    
    # Observer invalid coordinate value
    ({"lon": 10, "lat": True, "elevation": 2}, None, False, TypeError),
    
    # Observer valid float coordinates
    ({"lon": 10.0, "lat": 10.0, "elevation": 2.0}, "fake_obs", False, None),
    
    # Observer invalid coordinate value (str)
    ({"lon": 10, "lat": "10", "elevation": 2}, None, False, TypeError),
    
    # Invalid observer
    (123, None, False, TypeError)
  ]
)
def test_observer_instantiation(observer, expected_obs, is_code, expected_error):
  
  # Fake arguments for topocentric prediction
  args = make_pred_args(obs=observer)
  
  with (
    patch(
      "occultations.core.prediction.Observer",
      return_value="fake_obs",
    ) as mock_obs,
    patch(
      "occultations.core.prediction.estimate_prediction_step",
      return_value=10,
    ) as mock_step,
  ):
    
    # Case error
    if expected_error is not None:
      with pytest.raises(expected_error):
        estimate_prediction_args(
          diameter=args["diameter"],
          epoch=args["epoch"],
          eph=args["eph"],
          obs=args["obs"],
        )
      
      # The mocked functions must not be called
      mock_obs.assert_not_called()
      mock_step.assert_not_called()
    
    # Case no error
    else:
      _, sigma, _, _, _, reference_center, _ = estimate_prediction_args(
        diameter=args["diameter"],
        epoch=args["epoch"],
        eph=args["eph"],
        obs=args["obs"],
      )
      
      # Observer must be called once with the corresponding args as long as it is not geocenter
      if is_code:
        mock_obs.assert_called_once_with(
          code=observer
        )
      elif reference_center != 'geocenter':
        mock_obs.assert_called_once_with(
          lon=observer['lon'],
          lat=observer['lat'],
          height=observer['elevation']
        )
      else:
        mock_obs.assert_not_called()
      
      # The returning observer must be the expected obs
      assert reference_center == expected_obs
      
      # Sigma is always 3
      assert sigma == 3
      
      # Step function must be called once
      mock_step.assert_called_once_with(
        eph=args["eph"],
        radius=args["diameter"] / 2
      )


# Test step computation function


# Helper function to create a fake ephemeris
def create_fake_ephemeris(ra, distance, dec=None):

  # Convert inputs to arrays
  ra = np.asarray(ra, dtype=float)

  # Default declination
  if dec is None:
    dec = np.zeros(len(ra))

  dec = np.asarray(dec, dtype=float)

  # Convert invalid distances to NaN
  distance = [
    np.nan if value is None else value
    for value in distance
  ]

  distance = np.asarray(distance, dtype=float)

  # Create ephemeris table
  table = Table()

  # Create dates according to the number of positions
  table['time'] = (
    np.arange(len(ra)) + 2460676
  ) * u.d

  table['distance'] = distance * u.km

  # Create sky coordinates
  positions = SkyCoord(
    ra=ra * u.deg,
    dec=dec * u.deg,
    frame='icrs'
  )

  # Create fake ephemeris object
  eph = SimpleNamespace(
    table=table,
    get_position=lambda time: positions
  )

  return eph


# Test prediction step computation
def test_prediction_step_computation():

  # Create fake ephemeris with constant angular velocity
  eph = create_fake_ephemeris(
    ra=[0, 1, 2],
    distance=[1000, 1000, 1000]
  )
  
  # Build args using eph
  args = make_pred_args(eph=eph)
  radius = 1

  # Compute prediction step
  step = estimate_prediction_step(args["eph"], radius, args["safety"])

  # Expected angular velocity: 1 degree per day
  angular_velocity = np.deg2rad(1) / 86400

  # Expected angular radius
  angular_radius = np.arcsin(radius / 1000)

  # Expected prediction step
  expected_step = args["safety"] * 2 * angular_radius / angular_velocity

  assert step == pytest.approx(expected_step)

# Test maximum angular velocity is used
def test_prediction_step_max_angular_velocity():

  # Create fake ephemeris with variable angular velocity
  eph = create_fake_ephemeris(
    ra=[0, 1, 3],
    distance=[1000, 1000, 1000]
  )  
  args = make_pred_args(eph=eph)
  radius = 1
  step = estimate_prediction_step(eph, radius)

  # Maximum angular velocity: 2 degrees per day
  angular_velocity = np.deg2rad(2) / 86400
  angular_radius = np.arcsin(radius / 1000)
  expected_step = args['safety'] * 2 * angular_radius / angular_velocity

  assert step == pytest.approx(expected_step)

# Test minimum angular radius is used
def test_prediction_step_minimum_angular_radius():

  # Create fake ephemeris with variable distance
  eph = create_fake_ephemeris(
    ra=[0, 1, 2],
    distance=[1000, 2000, 3000]
  )
  args = make_pred_args(eph=eph)
  radius = 1
  step = estimate_prediction_step(eph, radius)

  # Minimum angular radius corresponds to maximum distance
  angular_radius = np.arcsin(radius / 3000)
  angular_velocity = np.deg2rad(1) / 86400
  expected_step = args['safety'] * 2 * angular_radius / angular_velocity

  assert step == pytest.approx(expected_step)

# Test safety parameter
@pytest.mark.parametrize("safety",[0.25, 0.5, 1.0])
def test_prediction_step_safety(safety):
  eph = create_fake_ephemeris(
    ra=[0, 1, 2],
    distance=[1000, 1000, 1000]
  )
  radius = 1
  step = estimate_prediction_step(eph, radius, safety)
  angular_velocity = np.deg2rad(1) / 86400
  angular_radius = np.arcsin(radius / 1000)
  expected_step = safety * 2 * angular_radius / angular_velocity

  assert step == pytest.approx(expected_step)

# Test zero angular velocity
def test_prediction_step_zero_angular_velocity():
  eph = create_fake_ephemeris(
    ra=[10, 10, 10],
    distance=[1000, 1000, 1000]
  )
  with pytest.raises(ValueError, match="zero angular velocity"):
    estimate_prediction_step(eph, radius=1)
    
# Test step with different values for radius
@pytest.mark.parametrize(
  "radius, expected_error, expected_step",
  [
    (-1, ValueError, None),
    (0, None, 0)
  ]
)
def test_prediction_step_different_radius(radius, expected_error, expected_step):
  eph = create_fake_ephemeris(
    ra=[0, 1, 2],
    distance=[1000, 1000, 1000]
  )
  if expected_error is not None:
    with pytest.raises(ValueError):
      estimate_prediction_step(eph, radius=radius)
  else:
    step = estimate_prediction_step(eph, radius=radius)
    assert step == expected_step

# Test step with different values for distance
@pytest.mark.parametrize(
  "distance, error_msg, radius",
  [
    ([-1, 1000, 1000], "Distance must be positive.", 1),
    ([0, 1000, 1000], "Distance must be positive.", 1),
    ([-1, -1, 1000], "Distance must be positive.", 1),
    ([0, 0, 1000], "Distance must be positive.", 1),
    ([50, 50, 50], "Radius cannot exceed distance.", 100),
    ([50, 100, 100], "Radius cannot exceed distance.", 100),
    ([None, 100, 100], "Invalid distance values.", 1),
    ([np.nan, 100, 100], "Invalid distance values.", 1),
    ([np.inf, 100, 100], "Invalid distance values.", 1)
  ]
)
def test_prediction_step_different_distances(distance, error_msg, radius):
  eph = create_fake_ephemeris(
    ra=[0, 1, 2],
    distance=distance
  )
  with pytest.raises(ValueError, match=error_msg):
    estimate_prediction_step(eph=eph, radius=radius)

# Test step with eph of 1 or 0 epochs
@pytest.mark.parametrize(
  "ra, distance, error_msg",
  [
    ([], [], "Ephemerides must have more than one date."),
    ([1], [10], "Ephemerides must have more than one date.")
  ]
)
def test_prediction_step_invalid_epochs(ra, distance, error_msg):
  eph = create_fake_ephemeris(
    ra=ra,
    distance=distance
  )
  with pytest.raises(ValueError, match=error_msg):
    estimate_prediction_step(eph=eph, radius=1)

# helper function to run get_topocentric_predictions with mocks
def topo_preds_with_mocks(args=None, verbose=False):
  if args is None:
    args = make_pred_args()
  with (
    patch(
      "occultations.core.prediction.estimate_prediction_args",
      return_value=(
        "fake_radius", 
        "fake_sigma", 
        "fake_start",
        "fake_stop",
        "fake_divs",
        "fake_reference_center",
        "fake_step",
      )
    ) as mock_args,
    patch(
      "occultations.core.prediction.prediction",
      return_value="fake_prediction"
    ) as mock_pred,
  ):
    pred, reference_center = get_topocentric_predictions(
      eph=args['eph'],
      epoch=args['epoch'],
      obs=args['obs'],
      diameter=args['diameter'],
      limit_magnitude=args['lim_mag'],
      verbose=verbose
    )
  return {
    "args": mock_args,
    "pred": mock_pred,
    "pred_table": pred,
    "reference_center": reference_center
  }
    
# Test topocentric prediction data management
def test_get_topocentric_predictions():
  args = make_pred_args()
  mocks = topo_preds_with_mocks()
  
  # We expect the correct arguments
  mocks['args'].assert_called_once_with(
    diameter=args['diameter'],
    epoch=args['epoch'],
    obs=args['obs'],
    eph=args['eph']
  )
  mocks['pred'].assert_called_once_with(
    time_beg="fake_start",
    time_end="fake_stop",
    ephem=args["eph"],
    reference_center="fake_reference_center",
    radius="fake_radius",
    mag_lim=args["lim_mag"],
    divs="fake_divs",
    step="fake_step",
    sigma="fake_sigma",
    verbose=False
  )
  
  # The return must be the return of the prediction function and the reference center from the other function
  assert mocks['pred_table'] == "fake_prediction"
  assert mocks['reference_center'] == "fake_reference_center"
  
# Helper function to create a fake prediction table and row
def create_fake_preds(ids=None, times=None):
  
  if not isinstance(ids, np.ndarray) and ids is None:
    ids = np.array(['123456', '654321', '09876'])
  
  if not isinstance(times, np.ndarray) and times is None:
    times = np.array([Time("2026-03-16"), Time("2026-11-10"), Time("2026-05-12")])

  # Create prediction table
  table = PredictionTable()
  table['GaiaDR3 Source ID'] = ids
  table['Epoch'] = times
  
  # Get a row
  row = table[1]
  
  # Return both the row and the table
  return table, row

# Helper function to run get_geocentric_predictions with mocks
def geo_preds_with_mocks(body_id="Ceres", event_row=None, pred_table=None, diameter=10, settings=None, verbose=False):
  
  # Default event row and settings for testing
  if event_row is None and pred_table is None:
    pred_table, event_row = create_fake_preds()
  elif event_row is None:
    _, event_row = create_fake_preds()
  elif pred_table is None:
    pred_table, _ = create_fake_preds()
    
  if settings is None:
    settings = {
      "database": "fake_database",
      "limit_magnitude": "fake_limit_magnitude"
    }
  
  # Run function with mocks
  with (
    patch(
      "occultations.core.prediction.get_eph",
      return_value="fake_eph"
    ) as mock_eph,
    patch(
      "occultations.core.prediction.EphemTable",
      return_value="fake_ephem_table"
    ) as mock_ephem_table,
    patch(
      "occultations.core.prediction.estimate_prediction_args",
      return_value=(
        "fake_radius",
        "fake_sigma",
        "fake_start",
        "fake_stop",
        "fake_divs",
        "fake_obs",
        "fake_step",
      )
    ) as mock_args,
    patch(
      "occultations.core.prediction.prediction",
      return_value=pred_table
    ) as mock_pred
  ):
    return_row = get_geocentric_prediction(
      body_id=body_id,
      event_row=event_row,
      diameter=diameter,
      settings=settings,
      verbose=verbose
    )
  
  return {
    "eph": mock_eph,
    "ephem_table": mock_ephem_table,
    "args": mock_args,
    "pred": mock_pred,
    "return": return_row
  }

# Function to test the correct identification of the event in a prediction table based on the star id
def test_correct_geocentric_event_extraction():
  
  # Get expected row
  _, row = create_fake_preds()
  
  # Run geocentric prediction with mocks
  mocks = geo_preds_with_mocks()
  
  # get_eph must be called once with the expected args
  mocks['eph'].assert_called_once_with(
    body="Ceres",
    epoch=ANY,
    database="fake_database",
    verbose=False
  )
  
  # EphemTable must be called once as well
  mocks['ephem_table'].assert_called_once_with(
    table="fake_eph",
    name="Ceres"
  )
  
  # estimate_prediction_args as well
  mocks['args'].assert_called_once_with(
    diameter=10,
    epoch=ANY,
    eph="fake_ephem_table"
  )
  
  # Same for prediction
  mocks['pred'].assert_called_once_with(
    time_beg="fake_start",
    time_end="fake_stop",
    ephem="fake_ephem_table",
    reference_center="fake_obs",
    radius="fake_radius",
    mag_lim="fake_limit_magnitude",
    divs="fake_divs",
    step="fake_step",
    sigma="fake_sigma",
    verbose=False
  )
  
  # The return must be the correct row
  assert mocks['return'] == row
  
# Function to test the correct small epoch range
def test_geo_epoch_range_generation():
  
  # Build the expected epoch
  expected_epoch = {
    "start": str(Time("2026-11-10") - '0.1d'),
    "stop": str(Time("2026-11-10") + '0.1d'),
    "step": "1m",
    "Number": 1000
  }
  
  # Run with mocks
  mocks = geo_preds_with_mocks()
  
  # The mocked functions must receive the expected epoch
  mocks['eph'].assert_called_once_with(
    body=ANY,
    epoch=expected_epoch,
    database=ANY,
    verbose=ANY
  )
  mocks['args'].assert_called_once_with(
    diameter=ANY,
    epoch=expected_epoch,
    eph="fake_ephem_table"
  )
  
  # The rest must be called once
  mocks['ephem_table'].assert_called_once()
  mocks['pred'].assert_called_once()
  
# Test error when the prediction table has no row with the specified star id
def test_no_event_for_star_id():
  
  # Create a row with a star id that is not in the default table
  ids = np.array(['09876', '333333', '123456'])
  _, event_row = create_fake_preds(ids=ids)
  
  # We expect an error as the star id from row is not in the prediction table
  with pytest.raises(ValueError, match="Could not find geocentric prediction"):
    mocks = geo_preds_with_mocks(event_row=event_row)
    
    # The mocked function must be called once as the error is later
    mocks['eph'].assert_called_once()
    mocks['ephem_table'].assert_called_once()
    mocks['args'].assert_called_once()
    mocks['pred'].assert_called_once()
    
# Test event extraction with multiple events with the same star id
def test_multiple_same_star_id():
  
  # Create a table with repeated star id
  ids = np.array(['654321', '654321', '12499878'])
  event_table, _ = create_fake_preds(ids=ids)
  
  # We expect the first event to be the one extracted
  mocks = geo_preds_with_mocks(pred_table=event_table)
  assert mocks['return'] == event_table[0]
  

# Test verbose argument propagation in topocentric predictions
def test_get_topocentric_predictions_verbose():
  args = make_pred_args()
  mocks = topo_preds_with_mocks(
    args=args,
    verbose=True
  )
  mocks['pred'].assert_called_once_with(
    time_beg="fake_start",
    time_end="fake_stop",
    ephem=args["eph"],
    reference_center="fake_reference_center",
    radius="fake_radius",
    mag_lim=args["lim_mag"],
    divs="fake_divs",
    step="fake_step",
    sigma="fake_sigma",
    verbose=True
  )
  

# Test error propagation from argument estimation
def test_get_topocentric_predictions_argument_error():
  args = make_pred_args()
  with (
    patch(
      "occultations.core.prediction.estimate_prediction_args",
      side_effect=ValueError("Invalid arguments.")
    ) as mock_args,
    patch(
      "occultations.core.prediction.prediction"
    ) as mock_pred,pytest.raises(
      ValueError,
      match="Invalid arguments."
    )
  ):
    get_topocentric_predictions(
      eph=args['eph'],
      epoch=args['epoch'],
      obs=args['obs'],
      diameter=args['diameter'],
      limit_magnitude=args['lim_mag']
    )
  mock_args.assert_called_once()
  mock_pred.assert_not_called()


# Test angular velocity when motion is only in declination
def test_prediction_step_declination_motion():
  eph = create_fake_ephemeris(
    ra=[10, 10, 10],
    dec=[0, 1, 3],
    distance=[1000, 1000, 1000]
  )
  radius = 1
  step = estimate_prediction_step(
    eph=eph,
    radius=radius
  )

  # Maximum angular velocity: 2 degrees per day
  angular_velocity = np.deg2rad(2) / 86400
  angular_radius = np.arcsin(radius / 1000)
  expected_step = (
    0.5 * 2 * angular_radius / angular_velocity
  )
  assert step == pytest.approx(expected_step)


# Test angular separation across RA zero
def test_prediction_step_ra_wraparound():
  eph = create_fake_ephemeris(
    ra=[359, 0, 1],
    dec=[0, 0, 0],
    distance=[1000, 1000, 1000]
  )
  step = estimate_prediction_step(
    eph=eph,
    radius=1
  )
  angular_velocity = np.deg2rad(1) / 86400
  angular_radius = np.arcsin(1 / 1000)
  expected_step = (
    0.5 * 2 * angular_radius / angular_velocity
  )
  assert step == pytest.approx(expected_step)
  
# Test geocentric prediction with empty prediction table
def test_empty_prediction_table():
  
  # Create a row
  ids = np.array(['09876', '333333', '123456'])
  _, event_row = create_fake_preds(ids=ids)
  
  # Create an empty table
  table_pred = PredictionTable()
  
  # We expect an error as the star id from row is not in the prediction table
  with pytest.raises(ValueError, match="Could not find geocentric prediction"):
    mocks = geo_preds_with_mocks(event_row=event_row, pred_table=table_pred)
    
    # The mocked function must be called once as the error is later
    mocks['eph'].assert_called_once()
    mocks['ephem_table'].assert_called_once()
    mocks['args'].assert_called_once()
    mocks['pred'].assert_called_once()