from unittest.mock import patch

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, SkyCoord
from astropy.time import Time
from astropy.utils import iers
from sora.observer import Observer

from occultations.core.context import get_moonlight, radec2altaz


# Test get moonlight calling astroplan external function, error handling, and percentage conversion
@pytest.mark.parametrize(
  "epoch, moonlight_fraction, moonlight_percentage, expected_error",
  [
    (Time("2026-09-09 00:00:00"), 0.654, 65.4, None),
    ("2026-09-09 00:00:00", 0.25, 25.0, None),
    (2026, 0.25, None, TypeError),
    (123.45, 0.25, None, TypeError),
    (None, 0.25, None, TypeError),
    ([], 0.25, None, TypeError),
    ({}, 0.25, None, TypeError)
  ]
)
def test_get_moonlight(epoch, moonlight_fraction, moonlight_percentage, expected_error):
  
  # Mock external function
  with patch(
    "occultations.core.context.moon_illumination",
    return_value=moonlight_fraction,
  ) as mock_illumination:
    
    # Case error
    if expected_error is not None:
      with pytest.raises(TypeError, match="Epoch must be an astropy Time object or a string containing the date."):
        result = get_moonlight(epoch)
        
    # Case no error
    else:
      result = get_moonlight(epoch)
    
  # The function must be called once if there was no error, and, when called, the result must be a percentage instead of a fraction
  if expected_error is not None:
    mock_illumination.assert_not_called()
  else:
    mock_illumination.assert_called_once_with(epoch)
    assert result == pytest.approx(moonlight_percentage)
    
# Tests for radec2altaz
class TestRadec2Altaz:
  
  # Create a fake SORA observer
  @pytest.fixture
  def observer(self):
    return Observer(
      lon=-75.6,
      lat=4.8,
      height=1000,
    )
    
  # Create fake equatorial coordinates
  @pytest.fixture
  def eq_coords(self):
    return SkyCoord(
      ra=120.5 * u.deg,
      dec=-25.3 * u.deg,
      frame="icrs"
    )
  
  # Test conversion with Time object
  @pytest.mark.parametrize(
    "epoch, expected_error",
    [
      (Time("2026-09-09 00:00:00"), None),
      ("2026-09-09 00:00:00", None),
      (2026, TypeError),
      (123.45, TypeError),
      (None, TypeError),
      ([], TypeError),
      ({}, TypeError)
    ]
  )
  def test_radec2altaz_epochs(self, epoch, expected_error, observer, eq_coords):
    
    # Case error (use iers to prevent internet connection dependence)
    if expected_error is not None:
      with (
        pytest.raises(TypeError), 
        iers.conf.set_temp("auto_download", False),
        iers.conf.set_temp("auto_max_age", None),
      ):
        result = radec2altaz(eq_coords, observer, epoch)
    
    # Case no error (same iers application)
    else:
      with (
        iers.conf.set_temp("auto_download", False),
        iers.conf.set_temp("auto_max_age", None),
      ):
        result = radec2altaz(eq_coords, observer, epoch)
    
      # Output must be SkyCoord in horizontal coordiante frame
      assert isinstance(result, SkyCoord)
      assert isinstance(result.frame, AltAz)
      
      # The reference epoch must be the given epoch
      assert result.frame.obstime == epoch
      
      # The observer location must be that of the given observer
      assert result.frame.location == observer.site
      
      # The horizontal coordinates must be finite
      assert np.isfinite(result.az.deg)
      assert np.isfinite(result.alt.deg)
  
  # Test invalid observers
  @pytest.mark.parametrize(
    "observer",
    [
      "500", None, 123, {}
    ]
  )
  def test_altaz_invalid_observer(self, observer, eq_coords):
    epoch = Time("2026-09-09 00:00:00")
    
    with (
      pytest.raises(
        TypeError, 
        match="Observer must be a SORA Observer object."
      ), 
      iers.conf.set_temp("auto_download", False),
      iers.conf.set_temp("auto_max_age", None),
    ):
      radec2altaz(eq_coords, observer, epoch)
      
  # Test invalid equatorial coordinates
    @pytest.mark.parametrize(
      "eq_coords",
      [
        "120.5 -25.3", None, 123, {}
      ]
    )
    def test_altaz_invalid_coordinates(self, observer, eq_coords):
      epoch = Time("2026-09-09 00:00:00")
      
      with (
        pytest.raises(
          TypeError, 
          match="Coordinates must be an astropy SkyCoord object."
        ),
        iers.conf.set_temp("auto_download", False),
        iers.conf.set_temp("auto_max_age", None),
      ):
        radec2altaz(eq_coords, observer, epoch)