import numpy as np
from sora.star import Star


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
    
# Function to compute the covariance matrix of the star position from Gaia DR3 and DR4
def star_unc(star_id, epoch, method="DR3"):
  match method:
    case "DR3":
      star = Star(code=star_id, epoch=epoch)
      return star.cov[0:2, 0:2]
    case "DR4":
      pass
    
# Function to propagate the covariance matrix of both the object ephemerides and the star position into the event ephemerides
def occ_unc(body_cov, star_cov, d0):
  
  # To verify the existence of an occultation event, the difference between the positions of the object and the star, in the local tangent plane, must be equal or less than the diameter of the object. Thus, the operation corresponds to: 
  
  # F(a_o, d_o, a_s, d_s) = [(a_o - a_s)*cos(d_0), d_o - d_s]. Where d_0 is the reference declination, a_o and d_o are the coordinates of the occulting object and, a_s and d_s are the coordinates of the occulted star. 
  
  # Computing the jacobian through partial derivatives of the operation based on each variable yields the following coeficient matrix (2 x 4, for 2 components and 4 variables). 
  # First row: Right Ascension. Second row: Declination. 
  # The columns follow the a_o, d_o, a_s and d_s order. 
  J = np.array([[np.cos(d0), 0, -np.cos(d0),  0],
                [         0, 1,           0, -1]])
  
  # The covariance matrix of all the variables corresponds to a diagonal 4x4 matrix with the object covariance matrix and the star covariance matrix in its diagonal (this is consistent with the variable order used when computing the jacobian: a_o, d_o, a_s, d_s). The rest of values are zero, as the position of the object does not affect the position of the star and viceversa.
  var_cov = np.zeros((4,4))
  var_cov[0:2, 0:2] = body_cov
  var_cov[2:4, 2:4] = star_cov
  
  # The propagation of uncertainty with the covariance method therefore states that the covariance matrix of the result from the operation is equal to the matricial multiplication between the jacobian matrix, the variable covariance matrix and the transposed jacobian matrix: C_F = J*C*J^T. This should yield a 2x2 matrix, representing the variance of each component and the covariance between components.
  return J @ var_cov @ J.T
  
def event_unc(occ_cov):
  pass