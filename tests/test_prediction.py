from types import SimpleNamespace
from unittest.mock import ANY, patch

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time
from sora.prediction.table import PredictionTable, PredictRow

from occultations.core.prediction import (
  estimate_prediction_args,
  estimate_prediction_step,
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
      estimate_prediction_args(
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
      mock_step.assert_called_once()


# Test step computation function

# Helper function to create a fake ephemeris
def create_fake_ephemeris(ra, distance):

  # Create ephemeris table
  table = Table()
  table['time'] = np.array([2460676, 2460677, 2460678]) * u.d
  table['distance'] = np.array(distance) * u.km

  # Create sky coordinates
  positions = SkyCoord(
    ra=np.array(ra) * u.deg,
    dec=np.zeros(len(ra)) * u.deg,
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
@pytest.mark.parametrize(
  "safety",
  [
    0.25,
    0.5,
    1.0
  ]
)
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

  with pytest.raises(
    ValueError,
    match="zero angular velocity"
  ):
    estimate_prediction_step(eph, radius=1)
    
# Helper function to create a fake prediction table and row
def create_fake_preds():

  # Create prediction table
  table = PredictionTable()
  table['GaiaDR3 Source ID'] = np.array(['123456', '654321', '09876'])
  table['Epoch'] = np.array([Time("2026-03-16"), Time("2026-11-10"), Time("2026-05-12")])
  
  # Get a row
  row = table[0]
  
  # Return both the row and the table
  return table, row