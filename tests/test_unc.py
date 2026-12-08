from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Row
from astropy.time import Time

from occultations.core import unc
from occultations.core.unc import (
  _star_cov_rpm,
  _star_unit_fix,
  get_along_cross_unc,
  get_dr4_data,
  get_dr4_star,
  jpl_unc,
  mpc_unc,
  occ_unc,
  spatial_motion,
  star_unc,
)


# Test invalid methods
class TestInvalidMethods:
  
  # JPL
  def test_jpl_unc_invalid_method(self):
    row = {
      "RA_3sigma": 6,
      "DEC_3sigma": 12,
    }
    with pytest.raises(ValueError):
      jpl_unc(row, method="banana")
  
  # MPC
  def test_mpc_unc_invalid_method(self):
    row = {"Uncertainty 3sig": 6}
    with pytest.raises(ValueError):
      mpc_unc(row, method="apple")
      
  # Gaia
  def test_unknown_method(self):
    with pytest.raises(ValueError, match="Unknown catalog"):
      star_unc(
        star_id="fake_star",
        epoch="fake_epoch",
        method="kiwi"
      )

# Test square method
class TestSqrMethods:
  
  # JPL math
  def test_jpl_unc_sqr(self):
    row = {
      "RA_3sigma": 6,
      "DEC_3sigma": 12,
    }
    result = jpl_unc(row, method="sqr")

    # We expect the following result
    expected = np.array([
      [4 * (1000**2), 0],
      [0, 16 * (1000**2)],
    ])
    np.testing.assert_allclose(result, expected)
  
  # MPC math
  def test_mpc_unc_sqr(self):
    row = {
      "Uncertainty 3sig": 6,
    }
    result = mpc_unc(row, method="sqr")

    # We expect the following result
    expected = np.array([
      [4 * (1000**2), 0],
      [0, 4 * (1000**2)],
    ])
    np.testing.assert_allclose(result, expected)

  # JPL matrix properties
  def test_jpl_unc_sqr_properties(self):
    row = {
      "RA_3sigma": 1.25,
      "DEC_3sigma": 7.64,
    }
    covariance = jpl_unc(row, method="sqr")
    
    # The matrix must be symmetric
    assert np.allclose(covariance, covariance.T)
    
    # Variances must not be negative
    assert np.all(np.diag(covariance) >= 0)
  
  # MPC matrix properties
  def test_mpc_unc_sqr_properties(self):
    row = {
      "Uncertainty 3sig": 2.903,
    }
    covariance = mpc_unc(row, method="sqr")
    
    # The matrix must be symmetric
    assert np.allclose(covariance, covariance.T)
    
    # Variances must not be negative
    assert np.all(np.diag(covariance) >= 0)
    
  # JPL 0 uncertainty
  def test_zero_uncertainty_jpl(self):
    row = {
      "RA_3sigma": 0,
      "DEC_3sigma": 0,
    }
    result = jpl_unc(row, method="sqr")

    # With no uncertainties, the covariance matrix must be of zeros
    assert np.array_equal(result, np.zeros((2, 2)))
    
  # MPC 0 uncertainty
  def test_zero_uncertainty_mpc(self):
    row = {
      "Uncertainty 3sig": 0
    }
    result = mpc_unc(row, method="sqr")

    # With no uncertainties, the covariance matrix must be of zeros
    assert np.array_equal(result, np.zeros((2, 2)))
  
# Test JPL covariance method (in MPC the covariance method yields the same as the square method because we consider its ellipse like a circle)
class TestJPLCovMethods:
  
  # Test math for different angles
  @pytest.mark.parametrize(
    "angle, expected",
    [
      (
        0, np.array([
          [4 * (1000**2), 0], 
          [0, 1 * (1000**2)]
        ])
      ),
      (
        90, np.array([
          [1 * (1000**2), 0],
          [0, 4 * (1000**2)],
        ])
      ),
      (
        45, np.array([
          [2.5 * (1000**2), 1.5 * (1000**2)],
          [1.5 * (1000**2), 2.5 * (1000**2)],
        ])
      )
    ]
  )
  def test_jpl_unc_cov(self, angle, expected):
    row = {
      'SMAA_3sigma': 6,
      'SMIA_3sigma': 3,
      'Theta_3sigma': angle
    }
    result = jpl_unc(row, method="cov")
    np.testing.assert_allclose(result, expected, atol=1e-9)
    
  # Test matrix properties
  def test_jpl_unc_cov_properties(self):
    row = {
      "SMAA_3sigma": 6,
      "SMIA_3sigma": 3,
      "Theta_3sigma": 37, 
    }
    covariance = jpl_unc(row, method="cov")
    
    # We expect the covariance matrix to be symmetric
    assert np.allclose(covariance, covariance.T)
    
    # The eigenvalues of the covariance matrix must not be negative
    eigenvalues = np.linalg.eigvalsh(covariance)
    assert np.all(eigenvalues >= 0)
    
    # Eigenvalues must match the principal variances
    expected = np.array([1 * (1000**2), 4 * (1000**2)])
    np.testing.assert_allclose(eigenvalues, expected)
    
    # The trace must remain constant after rotation
    assert np.isclose(np.trace(covariance), 5 * (1000**2))

# Test star helper functions
class TestStarHelperFunctions:

  # Test unit fixing
  def test_star_unit_fix(self):
    
    # Build a fake errors dictionary
    errors_dict = {
      "ra": 10 * u.deg,
      "dec": 15 * u.deg,
      "parallax": 0.5 * u.mas,
      "pmra": 5 * u.mas / u.yr,
      "pmdec": 5 * u.mas / u.yr,
      "rad_vel": 20 * u.km / u.s
    }
    
    # Make a copy
    fake_errors = errors_dict.copy()
    
    # Verify if the function fixes the units to the expected ones
    result = _star_unit_fix(errors_dict)
    
    assert result['ra'].unit == 'rad'
    assert result['dec'].unit == 'rad'
    assert result['parallax'].unit == 'rad'
    assert result['pmra'].unit == 'rad/yr'
    assert result['pmdec'].unit == 'rad/yr'
    assert result['rad_vel'].unit == 'km/yr'
    
    # Check if the conversions where done correctly
    assert result['ra'].value == (fake_errors['ra'].value * u.mas).to(u.rad).value
    assert result['dec'].value == (fake_errors['dec'].value * u.mas).to(u.rad).value
    assert result['parallax'].value == fake_errors['parallax'].to(u.rad).value
    assert result['pmra'].value == fake_errors['pmra'].to(u.rad / u.yr).value
    assert result['pmdec'].value == fake_errors['pmdec'].to(u.rad / u.yr).value
    assert result['rad_vel'].value == fake_errors['rad_vel'].to(u.km / u.yr).value
    
  # Test correlation matrix helper function
  class TestCorrelationMatrixFunction:
    
    # Setup
    @pytest.fixture(autouse=True)
    def setup(self, monkeypatch):
      
      # Arbitrary correlations
      self.correlations = [
        ("ra", "dec"),
        ("parallax", "pmra"),
      ]
      
      # Mock the correlations of gaiadr3 to the previous arbitrary ones
      monkeypatch.setattr(unc.gaiadr3, "correlations", self.correlations)
      
      # Build fake star object
      self.star = type("FakeStar", (), {})()
      
      # Arbitrary rhos
      self.star.meta_catalogue = {
        "ra_dec_corr": 0.5,
        "parallax_pmra_corr": -0.3,
      }
      
      # Define keys
      self.keys = ["ra", "dec", "parallax", "pmra", "pmdec", "rad_vel"]
      
      # Result
      self.result = unc._star_corr_mat(self.star, self.keys)
    
    # Test shape (must be 6x6)
    def test_star_corr_mat_shape(self):
      assert self.result.shape == (6, 6)
      
    # Test diagonal (all ones) and check that the matrix is symmetrical
    def test_star_corr_mat_diagonal_and_symmetry(self):
      np.testing.assert_array_equal(
        np.diag(self.result),
        np.ones(6)
      )
      np.testing.assert_allclose(
        self.result,
        self.result.T
      )
    
    # Test the correct construction of the matrix
    def test_star_corr_mat_values(self, monkeypatch):

      # Use a different order of keys
      keys = ["pmra", "rad_vel", "dec", "ra", "pmdec", "parallax"]
      monkeypatch.setattr(
          unc.gaiadr3,
          "correlations",
          self.correlations
      )
      result = unc._star_corr_mat(self.star, keys)

      # Expected matrix
      expected = np.eye(6)

      # ra-dec correlation
      expected[3, 2] = 0.5
      expected[2, 3] = 0.5

      # parallax-pmra correlation
      expected[5, 0] = -0.3
      expected[0, 5] = -0.3

      np.testing.assert_allclose(result, expected)
    
    # Test if the function ignores invalid values
    def test_star_corr_mat_ignores_invalid_values(self, monkeypatch):

      # Use different correlations
      correlations = [
        ("ra", "dec"),
        ("parallax", "pmra"),
        ("pmdec", "rad_vel"),
      ]
      monkeypatch.setattr(unc.gaiadr3, "correlations", correlations)
      self.star.meta_catalogue = {
        "ra_dec_corr": np.ma.masked,
        "parallax_pmra_corr": np.nan,
        "pmdec_rad_vel_corr": np.inf,
      }
      result = unc._star_corr_mat(self.star, self.keys)

      # Invalid correlations must remain zero
      assert result[0, 1] == 0
      assert result[2, 3] == 0
      assert result[4, 5] == 0

      # Matrix must remain the identity matrix
      np.testing.assert_array_equal(result, np.eye(6))
    
    # Test if the computation of correlations
    def test_star_corr_mat_processes_all_correlations(self, monkeypatch):

      # Define multiple correlations
      correlations = [
          ("ra", "dec"),
          ("parallax", "pmra"),
          ("pmdec", "rad_vel"),
      ]
      monkeypatch.setattr(unc.gaiadr3, "correlations", correlations)
      self.star.meta_catalogue = {
          "ra_dec_corr": 0.2,
          "parallax_pmra_corr": 0.4,
          "pmdec_rad_vel_corr": -0.6,
      }
      result = unc._star_corr_mat(self.star, self.keys)

      # All correlations must be present
      assert result[0, 1] == 0.2
      assert result[2, 3] == 0.4
      assert result[4, 5] == -0.6
    
  # Test covariance matrix's rpm col and row
  class TestStarCovRPM:
    
    # Setup
    @pytest.fixture(autouse=True)
    def setup(self):

      # Build fake star object
      self.star = type("FakeStar", (), {})()

      # Assign parallax and radvel to it
      self.star.parallax = 2 * u.mas
      self.star.rad_vel = 30 * u.km / u.s

      # Build fake errors dictionary
      self.errors_dict = {"rad_vel": 0.5 * u.km / u.yr}

      # Build arbitrary symmetric covariance matrix
      self.star_cov = np.eye(6)
      self.star_cov[0, 2] = 0.1
      self.star_cov[2, 0] = 0.1
      self.star_cov[1, 2] = -0.2
      self.star_cov[2, 1] = -0.2
      self.star_cov[3, 2] = 0.3
      self.star_cov[2, 3] = 0.3
      self.star_cov[4, 2] = -0.4
      self.star_cov[2, 4] = -0.4

      # Save original covariance matrix
      self.original_cov = self.star_cov.copy()

      # Run function
      self.result = _star_cov_rpm(
        self.star,
        self.errors_dict,
        self.star_cov
      )
    
    # Test matrix shape (6x6 as well)
    def test_star_cov_rpm_shape(self):
      assert self.result.shape == (6, 6)
      
    # Test that the original covariance matrix is preserved
    def test_star_cov_rpm_preserves_original_covariance(self):
      np.testing.assert_array_equal(
        self.result[:5, :5],
        self.original_cov[:5, :5]
      )
    
    # Test the covariance computation
    def test_star_cov_rpm_covariances(self):

      # Conversion factor
      A = u.au.to(u.km)

      # Partial derivative
      rv = self.star.rad_vel.to_value(u.km / u.yr)
      dmu_dparallax = rv / A

      # Expected covariances
      expected = (self.original_cov[:5, 2] * dmu_dparallax)
      np.testing.assert_allclose(
        self.result[:5, 5],
        expected
      )
      np.testing.assert_allclose(
        self.result[5, :5],
        expected
      )
      
    # Test the computation of rpm for the covariance matrix
    def test_star_cov_rpm_variance(self):
      A = u.au.to(u.km)

      # Extract values
      sigma_rv = self.errors_dict['rad_vel'].value
      rv = self.star.rad_vel.to_value(u.km / u.yr)
      parallax = self.star.parallax.to_value(u.rad)

      # Partial derivatives
      dmu_drv = parallax / A
      dmu_dparallax = rv / A

      # Expected variance
      expected = (dmu_drv**2 * sigma_rv**2 + dmu_dparallax**2 * self.original_cov[2, 2])
      np.testing.assert_allclose(self.result[5, 5], expected)
    
    # Test symmetry
    def test_star_cov_rpm_symmetry(self):
      np.testing.assert_allclose(self.result, self.result.T)
      
    # Test if the function returns the same modified matrix
    def test_star_cov_rpm_returns_modified_matrix(self):
      assert self.result is self.star_cov
    
  # Test modified spatial motion's covariance matrix return
  def test_spatial_motion_returns_full_covariance(self):

    # Build arbitrary covariance matrix
    covariance = np.eye(6)

    # Run spatial motion
    result = spatial_motion(
      ra=120,
      dec=30,
      pmra=5,
      pmdec=3,
      parallax=10,
      rad_vel=20,
      dt=100,
      cov_matrix=covariance
    )

    # Check that three elements are returned
    assert len(result) == 3
    _, _, propagated_cov = result

    # Check covariance dimensions
    assert propagated_cov.shape == (6, 6)

    # Check that covariance is symmetric
    np.testing.assert_allclose(propagated_cov, propagated_cov.T)
    
# Test star covariance matrix
class TestStarCov:
  
  # DR3
  class TestDR3:
    
    # Run function with mocks
    def star_unc_with_mocks(self, star_id=None, epoch=None, method="DR3"):
      
      # Default values for star_id and epoch
      if star_id is None:
        star_id = 'fake_star'
      if epoch is None:
        epoch = Time("2026-05-12")
      
      # Define fake errors for star object and make a copy
      original_errors = {
        'ra': 1 * u.deg,
        'dec': 2 * u.deg,
        'parallax': 3 * u.mas,
        'pmra': 4 * u.mas / u.yr,
        'pmdec': 5 * u.mas / u.yr,
        'rad_vel': 6 * u.km / u.s
      }
      fixed_errors = original_errors.copy()
      
      # Define fake correlation matrix
      corr = np.eye(6)
      corr[0, 1] = 0.5
      corr[1, 0] = 0.5
      
      # Define fake propagation matrix
      prop_mat = np.arange(36, dtype=float).reshape(6, 6)
      
      # Configure mocks
      with (
        patch(
          'occultations.core.unc.Star',
        ) as mock_star,
        patch(
          'occultations.core.unc._star_unit_fix',
          return_value=fixed_errors,
        ) as mock_unit,
        patch(
          'occultations.core.unc._star_corr_mat',
          return_value=corr,
        ) as mock_corr,
        patch(
          'occultations.core.unc._star_cov_rpm',
          return_value=prop_mat,
        ) as mock_rpm,
        patch(
          'occultations.core.unc.spatial_motion',
          return_value=(None, None, prop_mat),
        ) as mock_prop,
      ):
        
        # Configure returns from star function
        mock_star.return_value.errors = original_errors
        mock_star.return_value.ra = 120 * u.deg
        mock_star.return_value.dec = -25 * u.deg
        mock_star.return_value.pmra = 10 * u.mas / u.yr
        mock_star.return_value.pmdec = -5 * u.mas / u.yr
        mock_star.return_value.parallax = 20 * u.mas
        mock_star.return_value.rad_vel = 15 * u.km / u.s
        mock_star.return_value.epoch = Time("2016-01-01")
        
        # Run the function
        cov, d0 = star_unc(star_id, epoch, method)
      return {
        "star": mock_star,
        "unit": mock_unit,
        "corr": mock_corr,
        "rpm": mock_rpm,
        "prop": mock_prop,
        "cov": cov,
        "dec0": d0
      }
    
    # Test star instantiation
    def test_star_instantiation(self):
      
      # Run with mocks
      mocks = self.star_unc_with_mocks()
      
      # Star must be called once and with the correct args
      mocks['star'].assert_called_once_with(
        code="fake_star",
        epoch=Time("2026-05-12"),
        nomad=False
      )
    
    # Test unit fix calling
    def test_star_unit_fix_call(self):
      mocks = self.star_unc_with_mocks()
      
      # The unit correction must be called once
      mocks['unit'].assert_called_once()
      
      # Also, it must be called with the star errors
      errors_arg = mocks['unit'].call_args.args[0]
      assert errors_arg == mocks['star'].return_value.errors
      
      # And these errors must be a copy of the original and not the original
      assert errors_arg is not mocks['star'].return_value.errors
      
    # Test covariance building
    def test_star_cov_build(self):
      mocks = self.star_unc_with_mocks()
      
      # Extract covariance matrix from rpm call
      cov_arg = mocks['rpm'].call_args.kwargs['star_cov']
      
      # Compute expected covariance matrix
      keys = ['ra', 'dec', 'parallax', 'pmra', 'pmdec', 'rad_vel']
      sigma = np.array([
        mocks['unit'].return_value[key].value 
        for key in keys
      ])
      expected_cov = mocks['corr'].return_value * np.outer(sigma, sigma)
      
      # The used matrix must be the expected one
      np.testing.assert_allclose(cov_arg, expected_cov)
      
      # The correlation function must be called once
      mocks['corr'].assert_called_once_with(
        star=mocks['star'].return_value,
        keys=keys
      )
      
      # The rpm function must be called once
      mocks['rpm'].assert_called_once()
      
      # Extract args
      rpm_kwargs = mocks['rpm'].call_args.kwargs
      
      # Compare arguments with expected ones
      assert rpm_kwargs['star'] is mocks['star'].return_value
      assert rpm_kwargs['errors_dict'] is mocks['unit'].return_value
      np.testing.assert_allclose(rpm_kwargs['star_cov'], expected_cov)
      
    # Test spatial motion args
    def test_spatial_motion_args(self):
      mocks = self.star_unc_with_mocks()
      
      # Get star return
      star = mocks['star'].return_value
      
      # Extract spatial motion args
      kwargs = mocks['prop'].call_args.kwargs
      
      # Check stellar parameters
      assert kwargs['ra'] == star.ra
      assert kwargs['dec'] == star.dec
      assert kwargs['pmra'] == star.pmra
      assert kwargs['pmdec'] == star.pmdec
      assert kwargs['parallax'] == star.parallax
      assert kwargs['rad_vel'] == star.rad_vel
      
      # Check time difference
      expected_dt = (Time("2026-05-12").jyear - star.epoch.jyear) * u.yr
      assert kwargs['dt'] == expected_dt
      
      # Check covariance matrix
      np.testing.assert_array_equal(
        kwargs['cov_matrix'],
        mocks['rpm'].return_value
      )

      # Check function call
      mocks['prop'].assert_called_once()
      
    # Test correct covariance matrix portion extraction
    def test_cov_extraction(self):
      mocks = self.star_unc_with_mocks()
      
      # Compute expected matrix
      mat = np.arange(36).reshape(6,6)
      expected = mat[:2, :2] * u.rad.to(u.mas) ** 2
      
      # The returning matrix must be equal to the expected value
      np.testing.assert_allclose(mocks['cov'], expected)
      
      # The reference declination must be the same as the declination of the star
      assert mocks['dec0'] == mocks['star'].return_value.dec.value
      
      # The covariance matrix must be 2x2
      assert mocks['cov'].shape == (2,2)
      
      # Since the function makes a copy of the propagated matrix, they must not share memory
      assert not np.shares_memory(mocks['cov'], mocks['prop'].return_value[2])
      
  # Test DR4
  class TestDR4:
    
    # Create fake Gaia DR4 row
    @pytest.fixture
    def fake_dr4_row(self):
      return {
        "source_id": 4051506284553476736,
        "ref_epoch": 2016.0,
  
        "ra": 120.5,
        "ra_error": 0.2,
  
        "dec": -25.3,
        "dec_error": 0.3,
  
        "parallax": 2.5,
        "parallax_error": 0.1,
  
        "pmra": 12.4,
        "pmra_error": 0.4,
  
        "pmdec": -8.6,
        "pmdec_error": 0.5,
  
        "radial_velocity": 25.7,
        "radial_velocity_error": 1.2,
  
        "ra_dec_corr": 0.1,
        "ra_parallax_corr": 0.2,
        "ra_pmra_corr": 0.3,
        "ra_pmdec_corr": 0.4,
        "dec_parallax_corr": 0.5,
        "dec_pmra_corr": 0.6,
        "dec_pmdec_corr": 0.7,
        "parallax_pmra_corr": 0.8,
        "parallax_pmdec_corr": 0.9,
        "pmra_pmdec_corr": -0.1,
      }
      
    # Test astrometric parameters and their units
    def test_astrometric_parameters(self, fake_dr4_row):
      
      # Create star object
      star = get_dr4_star(fake_dr4_row)
      
      # Verify params and units
      assert star.ra == 120.5 * u.deg
      assert star.dec == -25.3 * u.deg
      assert star.parallax == 2.5 * u.mas
      assert star.pmra == 12.4 * u.mas / u.yr
      assert star.pmdec == -8.6 * u.mas / u.yr
      assert star.rad_vel == 25.7 * u.km / u.s
    
    # Test reference epoch
    def test_reference_epoch(self, fake_dr4_row):
      star = get_dr4_star(fake_dr4_row)
      
      # We expect this time object
      expected_epoch = Time(2016.0, format="jyear", scale="tcb")
      assert star.epoch == expected_epoch
      assert star.epoch.scale == "tcb"
      
    # Test uncertainties and their units
    def test_uncertainties(self, fake_dr4_row):
      star = get_dr4_star(fake_dr4_row)
      
      # We expect these errors
      expected_errors = {
        "ra": 0.2 * u.mas,
        "dec": 0.3 * u.mas,
        "parallax": 0.1 * u.mas,
        "pmra": 0.4 * u.mas / u.yr,
        "pmdec": 0.5 * u.mas / u.yr,
        "rad_vel": 1.2 * u.km / u.s,
      }
      assert star.errors.keys() == expected_errors.keys()
      for key, expected in expected_errors.items():
        assert star.errors[key] == expected
        
    # Test original catalogue data preservation
    def test_meta_catalogue(self, fake_dr4_row):
      star = get_dr4_star(fake_dr4_row)
      
      # The meta catalogue attribute should save the row directly
      assert star.meta_catalogue is fake_dr4_row
    
    # Test Gaia DR4 integration in star_unc
    def test_star_unc_dr4(self):

      # Define fake star data
      fake_row = {"source_id": 4051506284553476736}

      # Define fake DR4 star object
      errors = {
        "ra": 0.2 * u.mas,
        "dec": 0.3 * u.mas,
        "parallax": 0.1 * u.mas,
        "pmra": 0.4 * u.mas / u.yr,
        "pmdec": 0.5 * u.mas / u.yr,
        "rad_vel": 1.2 * u.km / u.s,
      }

      fake_star = SimpleNamespace(
        ra=120.5 * u.deg,
        dec=-25.3 * u.deg,
        parallax=2.5 * u.mas,
        pmra=12.4 * u.mas / u.yr,
        pmdec=-8.6 * u.mas / u.yr,
        rad_vel=25.7 * u.km / u.s,
        epoch=Time(2016.0, format="jyear", scale="tcb"),
        errors=errors,
      )

      # Define event epoch
      epoch = Time("2026-09-09 00:00:00")

      # Mock covariance matrix
      propagated_cov = np.eye(6)

      # Mock unit-fixed errors
      fixed_errors = {
        key: value
        for key, value in errors.items()
      }

      # Apply mocks
      with (
        patch(
          "occultations.core.unc.get_dr4_data",
          return_value=fake_row,
        ) as mock_dr4_data,
        patch(
          "occultations.core.unc.get_dr4_star",
          return_value=fake_star,
        ) as mock_dr4_star,
        patch(
          "occultations.core.unc.Star",
        ) as mock_star,
        patch(
          "occultations.core.unc._star_unit_fix",
          return_value=fixed_errors,
        ),
        patch(
          "occultations.core.unc._star_corr_mat",
          return_value=np.eye(6),
        ),
        patch(
          "occultations.core.unc._star_cov_rpm",
          return_value=np.eye(6),
        ),
        patch(
          "occultations.core.unc.spatial_motion",
          return_value=(None, None, propagated_cov),
        ) as mock_motion,
      ):

        # Run function using DR4
        result, d0 = star_unc(
          star_id=4051506284553476736,
          epoch=epoch,
          method="DR4",
        )

      # Verify Gaia DR4 selection
      mock_dr4_data.assert_called_once_with(4051506284553476736)
      mock_dr4_star.assert_called_once_with(fake_row)

      # Verify SORA Star was not instantiated
      mock_star.assert_not_called()

      # Verify spatial propagation
      mock_motion.assert_called_once()

      motion_args = mock_motion.call_args.kwargs

      assert motion_args["ra"] == fake_star.ra
      assert motion_args["dec"] == fake_star.dec
      assert motion_args["pmra"] == fake_star.pmra
      assert motion_args["pmdec"] == fake_star.pmdec
      assert motion_args["parallax"] == fake_star.parallax
      assert motion_args["rad_vel"] == fake_star.rad_vel

      # Verify covariance matrix and reference declination
      expected_cov = np.eye(2) * u.rad.to(u.mas)**2

      np.testing.assert_allclose(result, expected_cov)
      assert d0 == fake_star.dec.value
      
# Test event covariance matrix propagation
@pytest.mark.parametrize(
  "body_cov, star_cov, d0",
  [
    # Identity matrices
    (
        np.eye(2),
        np.eye(2),
        0
    ),
    # Independent variances
    (
        np.diag([2, 3]),
        np.diag([4, 5]),
        0
    ),
    # RA correction
    (
        np.diag([2, 3]),
        np.diag([4, 5]),
        np.deg2rad(60)
    ),
    # Non-diagonal covariance matrices
    (
        np.array([[4, 1], [1, 3]]),
        np.array([[2, 0.5], [0.5, 5]]),
        np.deg2rad(30)
    ),
    # Only stellar covariance
    (
        np.zeros((2, 2)),
        np.array([[2, 0.5], [0.5, 5]]),
        np.deg2rad(45)
    ),
    # Only object covariance
    (
        np.array([[4, 1], [1, 3]]),
        np.zeros((2, 2)),
        np.deg2rad(45)
    )
  ]
)
def test_event_cov_math(body_cov, star_cov, d0):
  
  # Compute expected result
  J = np.array([[np.cos(d0), 0, -1, 0],
                [         0, 1, 0, -1]])
  var_cov = np.zeros((4,4))
  var_cov[0:2, 0:2] = body_cov
  var_cov[2:4, 2:4] = star_cov
  expected = J @ var_cov @ J.T
  
  # Run the function with the current args
  result = occ_unc(
    body_cov=body_cov,
    star_cov=star_cov,
    d0=d0
  )
  
  # The result must be the same
  np.testing.assert_allclose(expected, result)
  
  # The result must also be 2x2
  assert result.shape == (2,2)
  
  # It must also be symmetric
  np.testing.assert_allclose(result, result.T)
  
  # The eigenvalues must not be definitely negative
  eigenvalues = np.linalg.eigvalsh(result)
  assert np.all(eigenvalues >= -1e-12)
  
  # The implementation also implicitly means that the event cov is the addition of the body and star covs (after applying the correction to the body ra)
  c = np.cos(d0)
  add = np.array([
    [
      c**2 * body_cov[0, 0] + star_cov[0, 0],
      c * body_cov[0, 1] + star_cov[0, 1]
    ],
    [
      c * body_cov[1, 0] + star_cov[1, 0],
      body_cov[1, 1] + star_cov[1, 1]
    ]
  ])
  np.testing.assert_allclose(result, add)
  
# Test along and across unc

# Helper function to build a SORA prediction row
def make_fake_pred_row(star_ra=0, star_dec=0, body_ra=0, body_dec=0, distance=2.0, velocity=20.0):
  return {
    'ICRS Star Coord at Epoch': SkyCoord(
      ra=star_ra * u.deg,
      dec=star_dec * u.deg,
      frame='icrs'
    ),
    'Geocentric Object Position': SkyCoord(
      ra=body_ra * u.deg,
      dec=body_dec * u.deg,
      frame='icrs'
    ),
    'Dist': distance,
    'Vel': velocity
  }

# Helper function to compute unit conversions
def expected_along_unc(shadow_sigma, velocity=20.0, distance=2.0):
  shadow_distance = (
    np.tan((shadow_sigma * u.mas).to(u.rad)) * (distance * u.au).to(u.km)
  )
  return (
    shadow_distance / (abs(velocity) * u.km / u.s)
  ).to(u.s)
  
@pytest.mark.parametrize(
  "pred_row, occ_cov, d0, expected_cross, expected_along",
  [
    
    # Horizontal TCA
    (
      make_fake_pred_row(body_ra=(10 * u.mas.to(u.deg))),
      np.array([
        [4, 1],
        [1, 9]
      ]),
      0,
      2 * u.mas,
      expected_along_unc(3)
    ),
    
    # Vertical TCA
    (
      make_fake_pred_row(body_dec=(10 * u.mas.to(u.deg))),
      np.array([
        [4, 1],
        [1, 9]
      ]),
      0,
      3 * u.mas,
      expected_along_unc(2)
    ),
    
    # Diagonal TCA
    (
      make_fake_pred_row(
        body_ra=6 * u.mas.to(u.deg),
        body_dec=8 * u.mas.to(u.deg)
      ),
      np.array([
        [4, 1],
        [1, 9]
      ]),
      0,
      np.sqrt(8.16) * u.mas,
      expected_along_unc(2.2)
    ),

    # RA correction using cos(d0)
    (
      make_fake_pred_row(
        body_ra=10 * u.mas.to(u.deg),
        body_dec=10 * u.mas.to(u.deg)
      ),
      np.array([
        [4, 1],
        [1, 9]
      ]),
      (60 * u.deg).to_value(u.rad),
      np.sqrt(8.8) * u.mas,
      expected_along_unc(np.sqrt(4.2))
    ),

    # RA wraparound (359.999 -> 0.001 degrees)
    (
      make_fake_pred_row(
        star_ra=359.999,
        body_ra=0.001
      ),
      np.array([
        [4, 1],
        [1, 9]
      ]),
      0,
      2 * u.mas,
      expected_along_unc(3)
    ),

    # Negative shadow velocity
    (
      make_fake_pred_row(
        body_ra=10 * u.mas.to(u.deg),
        velocity=-20.0
      ),
      np.array([
        [4, 1],
        [1, 9]
      ]),
      0,
      2 * u.mas,
      expected_along_unc(3, velocity=-20.0)
    ),
  ]
)
def test_along_cross_unc(pred_row, occ_cov, d0, expected_cross, expected_along):
  
  # Get results
  cross, along = get_along_cross_unc(
    pred_row=pred_row,
    occ_cov=occ_cov,
    d0=d0
  )
  
  # Compare numerical values
  assert u.isclose(cross, expected_cross)
  assert u.isclose(along, expected_along)

  # Check units
  assert cross.unit == u.mas
  assert along.unit == u.s
  
def test_undefined_tca_vector():

  # Create a fake prediction row with identical star and body positions
  pred_row = make_fake_pred_row(
    star_ra=120,
    star_dec=-25,
    body_ra=120,
    body_dec=-25
  )

  # Define the event covariance matrix
  occ_cov = np.eye(2)

  # An exception must be raised, as the object is over the star
  with pytest.raises(ValueError, match="TCA vector is undefined or numerically unstable"):
    get_along_cross_unc(
      pred_row=pred_row,
      occ_cov=occ_cov,
      d0=0
    )
    
# Test get_unc function
@pytest.mark.parametrize(
  "database, expected_unc",
  [
    ("JPL", "jpl"),
    ("MPC", "mpc"),
  ]
)
def test_get_unc(database, expected_unc, monkeypatch):

  # Create fake prediction row
  epoch = Time("2026-05-12T12:00:00")
  pred_row = {
    "GaiaDR3 Source ID": "123456789",
    "Epoch": epoch
  }

  # Define fake outputs
  body_eph = Mock(name="body_eph")
  body_cov = np.array([[1, 0], [0, 2]])
  star_cov = np.array([[3, 0], [0, 4]])
  d0 = 25 * u.deg
  occ_cov = np.array([[4, 0], [0, 6]])

  cross = 2 * u.mas
  along = 3 * u.s

  # Create mocks
  mock_get_eph = Mock(return_value=body_eph)
  mock_jpl_unc = Mock(return_value=body_cov)
  mock_mpc_unc = Mock(return_value=body_cov)
  mock_star_unc = Mock(return_value=(star_cov, d0))
  mock_occ_unc = Mock(return_value=occ_cov)
  mock_along_cross = Mock(return_value=(cross, along))

  # Patch functions
  monkeypatch.setattr(unc, "get_eph", mock_get_eph)
  monkeypatch.setattr(unc, "jpl_unc", mock_jpl_unc)
  monkeypatch.setattr(unc, "mpc_unc", mock_mpc_unc)
  monkeypatch.setattr(unc, "star_unc", mock_star_unc)
  monkeypatch.setattr(unc, "occ_unc", mock_occ_unc)
  monkeypatch.setattr(unc, "get_along_cross_unc", mock_along_cross)

  # Run function
  result = unc.get_unc(
    body_id="123",
    pred_row=pred_row,
    database=database,
    observer="W84"
  )

  # Check ephemeris retrieval
  mock_get_eph.assert_called_once_with(
    body="123",
    epoch=[epoch.value],
    database=database,
    obs_id="W84"
  )

  # Check correct uncertainty function
  if expected_unc == "jpl":
    mock_jpl_unc.assert_called_once_with(body_eph, method="cov")
    mock_mpc_unc.assert_not_called()
  else:
    mock_mpc_unc.assert_called_once_with(body_eph, methodo="cov")
    mock_jpl_unc.assert_not_called()

  # Check stellar uncertainty
  mock_star_unc.assert_called_once_with(
    star_id="123456789", 
    epoch=epoch, 
    method="DR3"
  )

  # Check event covariance
  mock_occ_unc.assert_called_once_with(
    body_cov=body_cov,
    star_cov=star_cov,
    d0=d0
  )

  # Check along-track and cross-track uncertainty
  mock_along_cross.assert_called_once_with(
    pred_row=pred_row, 
    occ_cov=occ_cov, 
    d0=d0
  )

  # Check returned uncertainties
  assert result == (cross, along)
  
# Test invalid database in get_unc
def test_get_unc_invalid_database(monkeypatch):

  # Create fake prediction row
  pred_row = {
    "GaiaDR3 Source ID": "123456789",
    "Epoch": Time("2026-05-12")
  }

  # Mock get_eph
  mock_get_eph = Mock()
  monkeypatch.setattr(unc, "get_eph", mock_get_eph)

  # Expect ValueError
  with pytest.raises(ValueError, match="The database must be JPL for Horizons or MPC for MPES."):
    unc.get_unc(
      body_id="123",
      pred_row=pred_row,
      database="UNKNOWN",
      observer="W84"
    )

  # Because of error, eph should not be called
  mock_get_eph.assert_not_called()
  
# Test get_dr4_data
def test_get_dr4_data():
  
  # Fake star id
  star_id = 4051506284553476736
  
  # Create fake gaia result
  fake_row = MagicMock()
  fake_results = [fake_row]
  
  # Mock Gaia Job
  fake_job = MagicMock()
  fake_job.get_results.return_value = fake_results
  
  # Mock execution
  with patch(
    "occultations.core.unc.Gaia.launch_job",
    return_value=fake_job,
  ) as mock_launch:
    result = get_dr4_data(star_id)
  
  # launch_job must be called once
  mock_launch.assert_called_once()
  
  # Extract fake query
  query = mock_launch.call_args.args[0]
  
  # The correct source ID must be in query
  assert f"WHERE source_id = {star_id}" in query
  
  # The requested table must be gaia dr4
  assert "FROM gaiadr4.gaia_source" in query
  
  # Verify columns
  expected_columns = [
    "source_id",
    "ref_epoch",
    "ra",
    "ra_error",
    "dec",
    "dec_error",
    "parallax",
    "parallax_error",
    "pmra",
    "pmra_error",
    "pmdec",
    "pmdec_error",
    "radial_velocity",
    "radial_velocity_error",
    "ra_dec_corr",
    "ra_parallax_corr",
    "ra_pmra_corr",
    "ra_pmdec_corr",
    "dec_parallax_corr",
    "dec_pmra_corr",
    "dec_pmdec_corr",
    "parallax_pmra_corr",
    "parallax_pmdec_corr",
    "pmra_pmdec_corr",
  ]
  for column in expected_columns:
    assert column in query
    
  # Results must be extracted once and must have the expected value
  fake_job.get_results.assert_called_once()
  assert result is fake_row