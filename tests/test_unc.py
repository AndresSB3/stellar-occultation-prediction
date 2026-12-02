import numpy as np
import pytest
from astropy import units as u

from occultations.core import unc
from occultations.core.unc import (
  _star_cov_rpm,
  _star_unit_fix,
  jpl_unc,
  mpc_unc,
  spatial_motion,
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
class TestCovMethods:
  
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
    np.testing.assert_allclose(
      propagated_cov,
      propagated_cov.T
    )