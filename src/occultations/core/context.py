from astroplan import moon_illumination
from astropy.coordinates import AltAz, SkyCoord, EarthLocation
import astropy.units as u
from astropy.time import Time
from sora import Observer


# Function to compute the moon's illumination for the given epoch
def get_moonlight(epoch):
  
  # Epoch can only be a str or a Time object
  if not isinstance(epoch, Time) and not isinstance(epoch, str):
    raise TypeError("Epoch must be an astropy Time object or a string containing the date.")

  # Compute illumination fraction
  moonlight_fraction = moon_illumination(epoch)
  
  # Convert to percentage and return the value
  return moonlight_fraction * 100

# Function to convert absolute equatorial coordinates to horizontal coordinates
def radec2altaz(eq_coords, obs, epoch):
  
  # The epoch must be a str or a Time object
  if not isinstance(epoch, Time) and not isinstance(epoch, str):
    raise TypeError("Epoch must be an astropy Time object or a string containing the date.")
  
  # The observer must be a sora observer object or a string saying geocenter
  if isinstance(obs, Observer):
    observer = obs.site
  elif isinstance(obs, str) and obs.lower() == 'geocenter':
    observer = EarthLocation.from_geocentric(0*u.m, 0*u.m, 0*u.m)
  else:
    raise TypeError("Observer must be a SORA Observer object or 'geocenter'.")
  
  # Coordinates must be skycoord coordinates
  if not isinstance(eq_coords, SkyCoord):
    raise TypeError("Coordinates must be an astropy SkyCoord object.")
  
  # Create AltAz reference frame
  altaz_frame = AltAz(
    obstime=epoch,
    location=observer
  )
  
  # Convert eq coordinates into altaz frame and return coordinates
  return eq_coords.transform_to(altaz_frame)

# Function to compute the maximum duration of the event
def get_max_duration(velocity, diameter):
  
  # Compute maximum duration using the diameter and the shadow velocity
  if isinstance(diameter, (float, int)) and not isinstance(diameter, bool):
    return abs(diameter / velocity)
  elif (
    isinstance(diameter, (list, tuple)) and 
    all(
      isinstance(x, (float, int)) and 
      not isinstance(x, (bool)) 
      for x in diameter
    )
  ):
    return abs(diameter[0] / velocity)
  else:
    raise TypeError("Diameter must be a list with upper and lower ranges of possible diameters or a value.")