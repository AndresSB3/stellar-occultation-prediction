from astroplan import moon_illumination
from astropy.coordinates import AltAz, SkyCoord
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
  
  # The observer must be a sora observer object
  if not isinstance(obs, Observer):
    raise TypeError("Observer must be a SORA Observer object.")
  
  # Coordinates must be skycoord coordinates
  if not isinstance(eq_coords, SkyCoord):
    raise TypeError("Coordinates must be an astropy SkyCoord object.")
  
  # Extract EarthLocation object from sora observer object
  observer = obs.site
  
  # Create AltAz reference frame
  altaz_frame = AltAz(
    obstime=epoch,
    location=observer
  )
  
  # Convert eq coordinates into altaz frame and return coordinates
  return eq_coords.transform_to(altaz_frame)