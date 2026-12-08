from types import SimpleNamespace

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astroquery.gaia import Gaia
from sora.star import Star
from sora.star.catalog import gaiadr3

from occultations.core.eph import get_eph


# Function to compute the covariance matrix of the object ephemerides from JPL Horizons
def jpl_unc(err_row, method="sqr"):
  match method:
    case "sqr":
      ra_var = (1000 * err_row['RA_3sigma'] / 3) ** 2
      dec_var = (1000 * err_row['DEC_3sigma'] / 3) ** 2
      return np.diag([ra_var, dec_var])
    case "cov":
      smaa_var = (1000 * err_row['SMAA_3sigma'] / 3) ** 2
      smia_var = (1000 * err_row['SMIA_3sigma'] / 3) ** 2
      theta = np.deg2rad(err_row['Theta_3sigma'])
      mat = np.diag([smaa_var, smia_var])
      rot = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta),  np.cos(theta)]
      ])
      return rot @ mat @ rot.T
    case _:
      raise ValueError(f"Unknown uncertainty method: {method}")

# Function to compute the covariance matrix of the object ephemerides from MPC MPES
def mpc_unc(err_row, method="sqr"):
  match method:
    case "sqr":
      var = (1000 * err_row['Uncertainty 3sig'] / 3) ** 2
      return np.diag([var, var])
    case "cov":
      var = (1000 * err_row['Uncertainty 3sig'] / 3) ** 2
      
      # theta = np.deg2rad(90 - err_row['Unc. P.A.']) # The angle is measured from north to east, therefore we must use the complement
      # mat = np.diag([var, var])
      # rot = np.array([
      #   [np.cos(theta), -np.sin(theta)],
      #   [np.sin(theta),  np.cos(theta)]
      # ])
      # return rot @ mat @ rot.T
      
      # Since we consider the error ellipse to be a circle, rotating it does not change its result
      return np.diag([var, var])
    case _:
      raise ValueError(f"Unknown uncertainty method: {method}")
    
# Helper function to fix and convert the units from the errors dictionary in star object of Gaia
def _star_unit_fix(errors_dict):
  
  # Fix SORA coord error units (they are wrongly labeled as deg instead of mas as stated in the Gaia database)
  errors_dict['ra'] = errors_dict['ra'].value * u.mas
  errors_dict['dec'] = errors_dict['dec'].value * u.mas
  
  # Convert mas to rad and second to year in each error value
  errors_dict['ra'] = errors_dict['ra'].to(u.rad)
  errors_dict['dec'] = errors_dict['dec'].to(u.rad)
  errors_dict['parallax'] = errors_dict['parallax'].to(u.rad)
  errors_dict['pmra'] = errors_dict['pmra'].to(u.rad / u.yr)
  errors_dict['pmdec'] = errors_dict['pmdec'].to(u.rad / u.yr)
  errors_dict['rad_vel'] = errors_dict['rad_vel'].to(u.km / u.yr)
  
  return errors_dict

# Helper function to build the correlation matrix of the star using the rho values given by meta_catalogue
def _star_corr_mat(star, keys):
  
  # Base for correlation matrix (6x6 identity matrix because of 6 variables)
  correlation_matrix = np.eye(6)

  # Index map based on the previous order of keys
  index_map = {key: i for i, key in enumerate(keys)}

  # Build the correlation matrix using index map and the given rho values
  for (key1, key2) in gaiadr3.correlations:
    
    # Extract keys
    i = index_map[key1]
    j = index_map[key2]
    
    # Get correlation column names
    corr_col = key1 + '_' + key2 + '_corr'
    
    # Extract the rho for the specific combination of keys
    rho = star.meta_catalogue[corr_col]
    
    # Save the rho value (correlation coefficient) in the correlation matrix (skip missing and masked values)
    if not np.ma.is_masked(rho) and np.isfinite(rho):
      correlation_matrix[i, j] = rho
      correlation_matrix[j, i] = rho
    
  # Return correlation matrix
  return correlation_matrix
  
# Helper function to build the column and row of the radial proper motion in the covariance matrix
def _star_cov_rpm(star, errors_dict, star_cov):

  # Conversion factor from AU to km
  A = u.au.to(u.km)

  # Extract radial velocity value in km/yr
  sigma_rv = errors_dict['rad_vel']
  rv = star.rad_vel.to_value(u.km / u.yr)

  # Extract the parallax in rad
  parallax = star.parallax.to_value(u.rad)

  # Partial derivatives
  dmu_drv = parallax / A
  dmu_dparallax = rv / A

  # Compute missing covariances
  star_cov[:5, 5] = star_cov[:5, 2] * dmu_dparallax
  star_cov[5, :5] = star_cov[:5, 5]

  # Compute missing variance (since gaia doesn't provide the covariance of the radial velocity and the parallax, we assume they are not correlated)
  star_cov[5, 5] = (
    (dmu_drv**2 * sigma_rv.value**2) + (dmu_dparallax**2 * star_cov[2, 2])
  )
  
  # Return new covariance matrix
  return star_cov

# Slightly modified spatial_motion function from SORA. Here we fix an inconsistency with the units and return the whole covariance matrix instead of only the variances
# Spatial motion from SORA
def spatial_motion(ra, dec, pmra, pmdec, parallax=0, rad_vel=0,  dt=0, cov_matrix=None):
  """Applies spatial motion to a star coordinate.

  This function supports either one star propagated to several ``dt`` values,
  or several stars propagated to one shared ``dt`` value. Astrometric
  parameter arrays are paired item by item and must all have the same shape;
  no broadcast is performed between star parameters. If ``cov_matrix`` is
  provided, only the one-star, one-or-many-``dt`` case is supported.

  Parameters
  ----------
  ra : `int`, `float`, `astropy.units.Quantity`
      Right Ascension of the star at t=0 epoch, in deg.

  dec : `int`, `float`, `astropy.units.Quantity`
      Declination of the star at t=0 epoch, in deg.

  pmra : `int`, `float`, `astropy.units.Quantity`
      Proper motion in RA*cos(DEC) of the star at t=0 epoch, in mas/year.

  pmdec : `int`, `float`, `astropy.units.Quantity`
      Proper motion in DEC of the star at t=0 epoch, in mas/year.

  parallax : `int`, `float`, `astropy.units.Quantity`, default=0
      Parallax of the star at t=0 epoch, in mas.

  rad_vel : `int`, `float`, `astropy.units.Quantity`, default=0
      Radial velocity of the star at t=0 epoch, in km/s.

  dt : `int`, `float`, `astropy.units.Quantity`, default=0
      Variation of time from catalogue epoch, in days.

  cov_matrix : `2D-array`, optional
      6x6 covariance matrix. It can only be used with one star. When ``dt``
      has multiple values, one propagated error is returned for each value.

  Returns
  -------
  coord : `astropy.coordinates.SkyCoord`
      Star coordinate propagated by spatial motion.
  errors : `numpy.ndarray`
      Returned only when ``cov_matrix`` is provided. Propagated coordinate
      uncertainties.
  """
  import astropy.constants as const

  A = (1*u.AU).to(u.km).value  # Astronomical units in km
  c = const.c.to(u.km/u.year).value  # light velocity

  if parallax is None:
      parallax = 0

  ra0 = np.asarray(u.Quantity(ra, unit=u.deg).to(u.rad).value, dtype=float)
  dec0 = np.asarray(u.Quantity(dec, unit=u.deg).to(u.rad).value, dtype=float)
  parallax_mas = np.asarray(u.Quantity(parallax, unit=u.mas).to(u.mas).value, dtype=float)
  pmra0 = np.asarray(u.Quantity(pmra, unit=u.mas/u.year).to(u.rad/u.year).value, dtype=float)
  pmdec0 = np.asarray(u.Quantity(pmdec, unit=u.mas/u.year).to(u.rad/u.year).value, dtype=float)
  ''' We modify rad_vel to be in km/yr instead of au/yr, this is because A is in km '''
  rad_vel0 = np.asarray(u.Quantity(rad_vel, unit=u.km/u.s).to(u.km/u.year).value, dtype=float)
  dt = np.asarray(u.Quantity(dt, unit=u.day).to(u.year).value, dtype=float)

  star_shapes = {
      'ra': np.shape(ra0),
      'dec': np.shape(dec0),
      'pmra': np.shape(pmra0),
      'pmdec': np.shape(pmdec0),
      'parallax': np.shape(parallax_mas),
      'rad_vel': np.shape(rad_vel0),
  }
  non_scalar_shapes = [shape for shape in star_shapes.values() if shape != ()]
  star_shape = non_scalar_shapes[0] if non_scalar_shapes else ()
  if any(shape != star_shape for shape in star_shapes.values()):
      raise ValueError(
          'Star astrometric parameters (ra, dec, pmra, pmdec, parallax, rad_vel) '
          'must all be scalars or have exactly the same shape.'
      )

  star_size = int(np.prod(star_shape)) if star_shape else 1
  dt_size = int(np.prod(dt.shape)) if dt.shape else 1
  if star_size > 1 and dt_size > 1:
      raise ValueError('spatial_motion accepts either several stars and one dt, or one star and several dt values.')

  if cov_matrix is not None:
      cov_matrix = np.asarray(cov_matrix, dtype=float)
      if cov_matrix.shape != (6, 6):
          raise ValueError('Covariance matrix must be a 6x6 matrix')
      if star_size > 1:
          raise ValueError('Covariance matrix propagation is only supported for one star.')

  # Eliminate negative, zero, or invalid parallaxes for the propagation itself.
  par = np.isfinite(parallax_mas) & (parallax_mas > 0)
  parallax0 = u.Quantity(np.where(par, parallax_mas, 1e-4), unit=u.mas).to(u.rad).value

  # normal triad relative to the celestial sphere
  # p0 points to growing RA, q0 to growing DEC and r0 to growing distance.
  p0 = np.stack([-np.sin(ra0), np.cos(ra0), np.zeros_like(ra0)], axis=-1)
  q0 = np.stack([-np.sin(dec0)*np.cos(ra0), -np.sin(dec0)*np.sin(ra0), np.cos(dec0)], axis=-1)
  r0 = np.stack([np.cos(dec0)*np.cos(ra0), np.cos(dec0)*np.sin(ra0), np.sin(dec0)], axis=-1)

  b0 = A/parallax0
  tau_0 = b0/c
  tau_A = A/c

  vec_b0 = b0[..., None]*r0  # distance vector
  vec_u0 = vec_b0/np.linalg.norm(vec_b0, axis=-1, keepdims=True)
  vec_mi0 = p0*pmra0[..., None] + q0*pmdec0[..., None]  # proper motion vector

  mi_r0 = rad_vel0/b0
  mi0 = np.sqrt(pmra0**2+pmdec0**2)  # total proper motion

  v0 = b0[..., None]*(r0*mi_r0[..., None]+vec_mi0)  # apparent space velocity
  v_r0 = np.linalg.norm(v0, axis=-1)

  # Scaling factors of time, distance and velocity due to light time
  v0_dt = vec_b0 + v0*dt[..., None]
  cross_norm = np.linalg.norm(np.cross(v0, vec_b0), axis=-1)
  f_T = ((dt + 2*tau_0)/(tau_0+(1-v_r0/c)*dt + np.sqrt(np.linalg.norm(v0_dt, axis=-1)**2
          + (2*dt/(c**2*tau_0))*cross_norm**2)/c))
  f_D = np.sqrt(1+2*mi_r0*dt*f_T + (mi0**2 + mi_r0**2)*(dt*f_T)**2)
  f_V = (1 + (tau_A/parallax0)*(mi_r0*(f_D - 1) + f_D*(mi0**2 + mi_r0**2)*dt*f_T))

  vec_u = (r0*(1 + mi_r0*dt*f_T)[..., None] + vec_mi0*(dt*f_T)[..., None])*f_D[..., None]
  vec_mi = (vec_mi0*(1 + mi_r0*dt*f_T)[..., None] - vec_u0*(mi0**2*f_T)[..., None])*(f_D**3*f_V)[..., None]
  mi_r = (mi_r0 + (mi0**2 + mi_r0**2)*dt*f_T)*f_D**2*f_V

  dec = np.arcsin(vec_u[..., 2])  # new dec
  ra = np.arctan2(vec_u[..., 1]/np.cos(dec), vec_u[..., 0]/np.cos(dec))  # new ra

  parallax = parallax0*f_D  # new parallax
  new_dist = A/parallax  # new distance

  par_out = np.broadcast_to(par, np.shape(ra))
  if np.all(par_out):
      coord = SkyCoord(ra*u.rad, dec*u.rad, new_dist*u.km)
  elif not np.any(par_out):
      coord = SkyCoord(ra*u.rad, dec*u.rad)
  else:
      coord = SkyCoord(ra*u.rad, dec*u.rad, np.where(par_out, new_dist, np.nan)*u.km)

  if cov_matrix is None:
      return coord

  def dot_last(left, right):
      return np.sum(left*right, axis=-1)

  p = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], axis=-1)
  q = np.stack([-np.sin(dec)*np.cos(ra), -np.sin(dec)*np.sin(ra), np.cos(dec)], axis=-1)

  Z = np.sqrt(1 + (dt + 2*tau_A/parallax0)*mi0**2*dt + (2 + mi_r0*dt)*mi_r0*dt)
  Y = parallax0*dt + tau_A*(1 + Z - mi_r0*dt)
  X = parallax0*dt + 2*tau_A

  # partial derivatives of the logarithm of the velocity factor
  # chi_parallax = (1/parallax0)*(1 - f_V)  # not used
  chi_pm = (tau_A/parallax0)*dt*f_T*f_D*(mi_r*dt*f_T - 2*f_V)
  chi_r = (tau_A/parallax0)*(f_V + f_D*(f_V + (1 + mi_r0*dt*f_T)*(mi_r*dt*f_T - 2*f_V)))
  # chi_T = -(tau_A/parallax0)*f_D**3*mi0**2*dt*f_T  # not used

  # partial derivatives of the logarithmic of the time factor
  psi_parallax = dt/X - (dt/Y)*(1 - (mi0**2*tau_A**2)/(Z*parallax0**2))
  psi_pm = -((dt*tau_A)/(Y*Z))*(dt + 2*tau_A/parallax0)
  psi_r = -(dt*tau_A/Y)*((1 + mi_r0*dt)/Z - 1)

  ni = vec_mi*(1 - dt*f_T*(3*mi_r/f_V + (tau_A/parallax0)*mi0**2*f_D**3*f_V))[..., None] - \
      vec_mi0*(f_D**3*f_V)[..., None]
  eta = mi_r*(1 - dt*f_T*(2*mi_r/f_V + (tau_A/parallax0)*mi0**2*f_D**3*f_V)) - mi_r0*f_D**2*f_V

  p_l = p/np.linalg.norm(p, axis=-1, keepdims=True)
  q_l = q/np.linalg.norm(q, axis=-1, keepdims=True)

  pmra = dot_last(p_l, vec_mi)  # new pmra
  pmdec = dot_last(q_l, vec_mi)  # new pmdec

  # Jacobian matrix
  J = np.zeros(np.shape(ra) + (6, 6))

  # d(alpha)/d(valores inicias)
  J[..., 0, 0] = dot_last(p_l, p0)*(1 + mi_r0*dt*f_T)*f_D - dot_last(p_l, r0)*pmra0*dt*f_T*f_D
  J[..., 0, 1] = dot_last(p_l, q0)*(1 + mi_r0*dt*f_T)*f_D - dot_last(p_l, r0)*pmdec0*dt*f_T*f_D
  J[..., 0, 2] = - dot_last(p_l, r0)*f_D*psi_parallax
  J[..., 0, 3] = dot_last(p_l, p0)*dt*f_T*f_D - dot_last(p_l, r0)*pmra0*f_D*psi_pm
  J[..., 0, 4] = dot_last(p_l, q0)*dt*f_T*f_D - dot_last(p_l, r0)*pmdec0*f_D*psi_pm
  J[..., 0, 5] = - pmra*(dt*f_T)**2/f_V - dot_last(p_l, r0)*f_D*psi_r

  # d(delta)/d(valores inicias)
  J[..., 1, 0] = dot_last(q_l, p0)*(1 + mi_r0*dt*f_T)*f_D - dot_last(q_l, r0)*pmra0*dt*f_T*f_D
  J[..., 1, 1] = dot_last(q_l, q0)*(1 + mi_r0*dt*f_T)*f_D - dot_last(q_l, r0)*pmdec0*dt*f_T*f_D
  J[..., 1, 2] = - dot_last(q_l, r0)*f_D*psi_parallax
  J[..., 1, 3] = dot_last(q_l, p0)*dt*f_T*f_D - dot_last(q_l, r0)*pmra0*f_D*psi_pm
  J[..., 1, 4] = dot_last(q_l, q0)*dt*f_T*f_D - dot_last(q_l, r0)*pmdec0*f_D*psi_pm
  J[..., 1, 5] = - pmdec*(dt*f_T)**2/f_V - dot_last(q_l, r0)*f_D*psi_r

  # d(parallax)/d(valores inicias)
  J[..., 2, 0] = 0
  J[..., 2, 1] = 0
  J[..., 2, 2] = f_D - parallax*(mi_r*dt*f_T/f_V)*psi_parallax
  J[..., 2, 3] = - parallax*pmra0*((dt*f_T)**2*f_D**2 + (mi_r*dt*f_T/f_V)*psi_pm)
  J[..., 2, 4] = - parallax*pmdec0*((dt*f_T)**2*f_D**2 + (mi_r*dt*f_T/f_V)*psi_pm)
  J[..., 2, 5] = - parallax*((1 + mi_r0*dt*f_T)*dt*f_T*f_D**2 + (mi_r*dt*f_T/f_V)*psi_r)

  # d(pmra)/d(valores inicias)
  J[..., 3, 0] = - dot_last(p_l, p0)*mi0**2*dt*f_T*f_D**3*f_V - dot_last(p_l, r0)*pmra0*(1+mi_r0*dt*f_T)*f_D**3*f_V
  J[..., 3, 1] = - dot_last(p_l, q0)*mi0**2*dt*f_T*f_D**3*f_V - dot_last(p_l, r0)*pmdec0*(1+mi_r0*dt*f_T)*f_D**3*f_V
  J[..., 3, 2] = dot_last(p_l, ni)*psi_parallax
  J[..., 3, 3] = dot_last(p_l, p0)*(1 + mi_r0*dt*f_T)*f_D**3*f_V - 2*dot_last(p_l, r0)*pmra0*dt*f_T*f_D**3*f_V \
      - 3*pmra*pmra0*(dt*f_T)**2*f_D**2*f_V + pmra*pmra0*chi_pm + dot_last(p_l, ni)*pmra0*psi_pm
  J[..., 3, 4] = dot_last(p_l, q0)*(1 + mi_r0*dt*f_T)*f_D**3*f_V - 2*dot_last(p_l, r0)*pmdec0*dt*f_T*f_D**3*f_V \
      - 3*pmra*pmdec0*(dt*f_T)**2*f_D**2*f_V + pmra*pmdec0*chi_pm + dot_last(p_l, ni)*pmdec0*psi_pm
  J[..., 3, 5] = dot_last(p_l, (vec_mi0*f_D[..., None] - 3*vec_mi*(1 + mi_r0*dt*f_T)[..., None]))*dt*f_T*f_D**2*f_V

  # d(pmdec)/d(valores inicias)
  J[..., 4, 0] = - dot_last(q_l, p0)*mi0**2*dt*f_T*f_D**3*f_V - dot_last(q_l, r0)*pmra0*(1+mi_r0*dt*f_T)*f_D**3*f_V
  J[..., 4, 1] = - dot_last(q_l, q0)*mi0**2*dt*f_T*f_D**3*f_V - dot_last(q_l, r0)*pmdec0*(1+mi_r0*dt*f_T)*f_D**3*f_V
  J[..., 4, 2] = dot_last(q_l, ni)*psi_parallax
  J[..., 4, 3] = dot_last(q_l, p0)*(1 + mi_r0*dt*f_T)*f_D**3*f_V - 2*dot_last(q_l, r0)*pmra0*dt*f_T*f_D**3*f_V \
      - 3*pmdec*pmra0*(dt*f_T)**2*f_D**2*f_V + pmdec*pmra0*chi_pm + dot_last(q_l, ni)*pmra0*psi_pm
  J[..., 4, 4] = dot_last(q_l, q0)*(1 + mi_r0*dt*f_T)*f_D**3*f_V - 2*dot_last(q_l, r0)*pmdec0*dt*f_T*f_D**3*f_V \
      - 3*pmdec*pmdec0*(dt*f_T)**2*f_D**2*f_V + pmdec*pmdec0*chi_pm + dot_last(q_l, ni)*pmdec0*psi_pm
  J[..., 4, 5] = dot_last(q_l, (vec_mi0*f_D[..., None] - 3*vec_mi*(1 + mi_r0*dt*f_T)[..., None]))*dt*f_T*f_D**2*f_V

  # d(rad_vel)/d(valores inicias)
  J[..., 5, 0] = 0
  J[..., 5, 1] = 0
  J[..., 5, 2] = eta*psi_parallax
  J[..., 5, 3] = 2*pmra0*(1 + mi_r0*dt*f_T)*dt*f_T*f_D**4*f_V + pmra0*mi_r*chi_pm + pmra0*eta*psi_pm
  J[..., 5, 4] = 2*pmdec0*(1 + mi_r0*dt*f_T)*dt*f_T*f_D**4*f_V + pmdec0*mi_r*chi_pm + pmdec0*eta*psi_pm
  J[..., 5, 5] = ((1 + mi_r0*dt*f_T)**2 - mi0**2*(dt*f_T)**2)*f_D**4*f_V + mi_r*chi_r + eta*psi_r

  # Propagated covariance matrix
  C = np.matmul(np.matmul(J, cov_matrix), np.swapaxes(J, -1, -2))

  err = np.sqrt(np.stack([C[..., i, i] for i in np.arange(3)], axis=-1))
  if not np.all(par_out):
      err = err[..., :2]

  '''We modify the return value to include the whole covariance matrix instead of only the variances'''
  return coord, err, C

# Function to query data from Gaia DR4 using astroquery
def get_dr4_data(star_id):
  
  # Build query
  query = f"""
  SELECT
    source_id,
    ref_epoch,

    ra, ra_error, 
    dec, dec_error,
    parallax, parallax_error,
    pmra, pmra_error,
    pmdec, pmdec_error,
    radial_velocity, radial_velocity_error,

    ra_dec_corr,
    ra_parallax_corr,
    ra_pmra_corr,
    ra_pmdec_corr,
    dec_parallax_corr,
    dec_pmra_corr,
    dec_pmdec_corr,
    parallax_pmra_corr,
    parallax_pmdec_corr,
    pmra_pmdec_corr
      
  FROM gaiadr4.gaia_source
  WHERE source_id = {star_id}
  """

  # Launch job
  job = Gaia.launch_job(query)

  # Return results
  return job.get_results()[0]

# Helper function to instantiate a simple namespace star object that has the same attributes as the star object from SORA but using the data from the Gaia DR4 row
# Function to save gaiadr4 data in a simple class
def get_dr4_star(row):

  # Empty class container
  star = SimpleNamespace()

  # Astrometric parameters
  star.ra = row['ra'] * u.deg
  star.dec = row['dec'] * u.deg
  star.parallax = row['parallax'] * u.mas
  star.pmra = row['pmra'] * u.mas / u.yr
  star.pmdec = row['pmdec'] * u.mas / u.yr

  # Radial velocity
  star.rad_vel = row['radial_velocity'] * u.km / u.s

  # Reference epoch
  star.epoch = Time(
    row['ref_epoch'],
    format='jyear',
    scale='tcb'
  )

  # Uncertainties
  star.errors = {
    'ra': row['ra_error'] * u.mas,
    'dec': row['dec_error'] * u.mas,
    'parallax': row['parallax_error'] * u.mas,
    'pmra': row['pmra_error'] * u.mas / u.yr,
    'pmdec': row['pmdec_error'] * u.mas / u.yr,
    'rad_vel': row['radial_velocity_error'] * u.km / u.s
  }

  # Correlation data
  star.meta_catalogue = row

  # Return object
  return star

# Function to compute the covariance matrix of the star position from Gaia DR3 and DR4
def star_unc(star_id, epoch, method="DR3"):
  
  # Depending on the method, use data from DR3 or DR4
  match method:
    
    # Case Gaia DR3 (basic case with SORA)
    case "DR3":
      
      # Instantiate the Star object using the star_id and the epoch of the event (nomad=False to prevent any errors)
      star = Star(code=star_id, epoch=epoch, nomad=False)
    
    # Currently, gaia dr4 is not available
    case "DR4":
      
      # Query data from Gaia DR4 using astroquery
      dr4_row = get_dr4_data(star_id)
      
      # Instantiate a simple namespace star object using the data from Gaia DR4
      star = get_dr4_star(dr4_row)
    
    # Unknown method
    case _:
      raise ValueError(f"Unknown catalog: {method}.")
    
  # Extract errors from the star object
  errors_dict = star.errors.copy()
  
  # Extract the reference declination for the current local tangent plane
  d0 = star.dec.value
  
  # Fix and convert error units
  errors_dict = _star_unit_fix(errors_dict)
  
  # Variable order
  keys = ['ra', 'dec', 'parallax', 'pmra', 'pmdec', 'rad_vel']

  # Build error list using the previous order and the dictionary with the correct units
  errors = np.array([errors_dict[key].value for key in keys])
  
  # Build correlation matrix
  correlation_matrix = _star_corr_mat(star=star, keys=keys)
  
  # Build covariance matrix for gaia's reference epoch (J2016)
  star_cov = correlation_matrix * np.outer(errors, errors)
  
  # Build the radial proper motion column and row in the covariance matrix
  star_cov = _star_cov_rpm(
    star=star, 
    errors_dict=errors_dict, 
    star_cov=star_cov
  )
  
  # Calculate time difference between gaia's reference and the event epoch
  dt = (epoch.jyear - star.epoch.jyear) * u.yr
  
  # Propagate the stellar position covariance matrix to the event's epoch using the slightly modified sora spatial motion function
  _, _, propagated_cov = spatial_motion(
    ra=star.ra,
    dec=star.dec,
    pmra=star.pmra,
    pmdec=star.pmdec,
    parallax=star.parallax,
    rad_vel=star.rad_vel,
    dt=dt,
    cov_matrix=star_cov
  )
  
  # Extract the segment of the covariance matrix associated with the stellar position
  star_pos_cov = propagated_cov[:2, :2].astype(float, copy=True)
  
  # Convert the errors back to mas for it to be consistent with the object ephemerides covariance matrix
  rad_to_mas = u.rad.to(u.mas)
  star_pos_cov *= rad_to_mas**2
  
  # Return the stellar position covariance matrix propagated to the events epoch
  return star_pos_cov, d0
    
# Function to propagate the covariance matrix of both the object ephemerides and the star position into the event ephemerides
def occ_unc(body_cov, star_cov, d0):
  
  # To verify the existence of an occultation event, the difference between the positions of the object and the star, in the local tangent plane, must be equal or less than the diameter of the object. Thus, the operation corresponds to: 
  
  # F(a_o, d_o, a_s, d_s) = [a_o*cos(d_0) - a_s, d_o - d_s]. Where d_0 is the reference declination, a_o and d_o are the coordinates of the occulting object and, a_s and d_s are the coordinates of the occulted star (the star is already in the local tangent plane, that is why it is not multiplying a cosine)
  
  # Computing the jacobian through partial derivatives of the operation based on each variable yields the following coeficient matrix (2 x 4, for 2 components and 4 variables). 
  # First row: Right Ascension. Second row: Declination. 
  # The columns follow the a_o, d_o, a_s and d_s order. 
  J = np.array([[np.cos(d0), 0, -1,  0],
                [         0, 1,  0, -1]])
  
  # The covariance matrix of all the variables corresponds to a diagonal 4x4 matrix with the object covariance matrix and the star covariance matrix in its diagonal (this is consistent with the variable order used when computing the jacobian: a_o, d_o, a_s, d_s). The rest of values are zero, as the position of the object does not affect the position of the star and viceversa.
  var_cov = np.zeros((4,4))
  var_cov[0:2, 0:2] = body_cov
  var_cov[2:4, 2:4] = star_cov
  
  # The propagation of uncertainty with the covariance method therefore states that the covariance matrix of the result from the operation is equal to the matricial multiplication between the jacobian matrix, the variable covariance matrix and the transposed jacobian matrix: C_F = J*C*J^T. This should yield a 2x2 matrix, representing the variance of each component and the covariance between components.
  return J @ var_cov @ J.T

# Function to compute the along-track and cross-track uncertainty
def get_along_cross_unc(pred_row, occ_cov, d0):
  
  # Extract star and body positions, distance from Earth to body, and shadow velocity magnitude from topocentric prediction row
  star_pos = pred_row['ICRS Star Coord at Epoch']
  body_pos = pred_row['Geocentric Object Position']
  body_distance = (pred_row['Dist'] * u.au).to(u.km)
  shadow_velocity = pred_row['Vel'] * u.km / u.s
  
  # Compute the difference in position of the body and star using the J2016 star position as reference (just like with the uncertainties)
  delta_ra = (body_pos.ra - star_pos.ra).wrap_at(180 * u.deg) * np.cos(d0)
  delta_dec = body_pos.dec - star_pos.dec

  # Build the tca unitary vector using the previous two differences
  magnitude = np.sqrt(delta_ra.mas ** 2 + delta_dec.mas ** 2)
  if magnitude < 1e-10:
    raise ValueError("The TCA vector is undefined or numerically unstable.")
  tca_vec = np.array([delta_ra.mas, delta_dec.mas]) / magnitude

  # The tca unitary vector is perpendicular to the trajectory of the shadow's object, thus, to get the shadow vector we just have to find a perpendicular vector to this one
  shadow_vec = np.array([delta_dec.mas, -delta_ra.mas]) / magnitude

  # Build the rotation matrix
  R = np.vstack((shadow_vec, tca_vec))

  # Rotate the reference frame of the covariance matrix to match the shadow trajectory
  shadow_cov = R @ occ_cov @ R.T

  # Extract the variances and compute the standard deviations. Convert to radians for the shadow sigma to get the along track uncertainty
  shadow_sigma = (np.sqrt(shadow_cov[0,0]) * u.mas).to(u.rad)
  cross_track = np.sqrt(shadow_cov[1,1]) * u.mas

  # Convert shadow sigma to distance using the distance from Earth to the object
  shadow_sigma_distance = (np.tan(shadow_sigma) * body_distance).to(u.km)

  # Convert the shadow sigma distance into time using the shadow velocity magnitude from the topocentric table
  along_track = np.abs((shadow_sigma_distance / shadow_velocity).to(u.s))
  
  return cross_track, along_track
  
# Main function to compute the uncertainty of a stellar occultation event prediction
def get_unc(body_id, pred_row, database, observer, star_catalog="DR3"):
  
  # Validate database
  if "JPL" not in database and "MPC" not in database:
    raise ValueError("The database must be JPL for Horizons or MPC for MPES.")
  
  # Extract star id and tca epoch from topocentric prediction row
  star_id = pred_row['GaiaDR3 Source ID']
  epoch_occ = pred_row['Epoch']
  
  # Get ephemerides in the event epoch to extract the body uncertainty
  body_eph_occ = get_eph(
    body=body_id, 
    epoch=[epoch_occ.value], 
    database=database, 
    obs_id=observer
  )
  
  # Extract covariance matrix from the object ephemerides
  if "JPL" in database:
    body_cov = jpl_unc(body_eph_occ, method="cov")
  elif "MPC" in database:
    body_cov = mpc_unc(body_eph_occ, methodo="cov")
  else:
    raise ValueError("The database must be JPL for Horizons or MPC for MPES.")
  
  # Extract covariance matrix and declination reference from the stellar position
  star_cov, d0 = star_unc(
    star_id=star_id,
    epoch=epoch_occ,
    method=star_catalog
  )
  
  # Compute event covariance matrix
  occ_cov = occ_unc(
    body_cov=body_cov, 
    star_cov=star_cov, 
    d0=d0
  )
  
  # Compute cross-track and along-track uncertainty
  cross, along = get_along_cross_unc(
    pred_row=pred_row, 
    occ_cov=occ_cov, 
    d0=d0
  )
  
  return cross, along