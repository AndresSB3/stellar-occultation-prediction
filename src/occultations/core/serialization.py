from occultations.core.context import get_max_duration, get_moonlight, radec2altaz


# Function to convert dataframe with prediction row data into overview dictionary
def get_overview(pred_row, body, obs):
  
  # Remove the specific information to leave only the overview information
  event = pred_row.drop(columns=[
    "Body RA (°)",
    "Body DEC (°)",
    "C/A (arcsec)",
    "P/A (°)",
    "Shadow Velocity (km/s)",
    "Body Distance (AU)",
    "Sub-Stellar Longitude (°)",
    "Sub-Stellar Time (hh:mm)"
  ]).rename(columns={
    "Epoch (UTC)": "epoch",
    "G (mag)": "g",
    'Moon Illumination (%)': "moonlight",
    "Moon-Star Separation (°)": "moon_sep",
    "Sun-Star Separation (°)": "sun_sep",
    'Star AZ (°)': "az",
    'Star ALT (°)': "alt",
    "Star RA (°)": "ra",
    "Star DEC (°)": "dec",
    "Maximum Duration (s)": "t",
    "GaiaDR3 Star ID": "star",
  })
  
  # Convert dataframe row to a dictionary
  event = event.iloc[0].to_dict()
  
  # Convert epoch to a value JSON friendly
  event['epoch'] = event['epoch'].utc.isot
  
  # Return dictionary with meta data and event data for fetching
  return {
    "prediction_type": "topocentric",
    "object": str(body),
    "observer": obs,
    "event": event
  }
  
# Function to build the data from topocentric event row
def build_data(row, reference_center, diameter):
  
  # Compute maximum duration of the event using the diameter and shadow velocity
  max_duration = get_max_duration(
    velocity=row['Vel'],
    diameter=diameter
  )
  
  # Compute moon illumination for the current prediction epoch
  moonlight = get_moonlight(epoch=row['Epoch'])
  
  # Compute horizontal coordinates for the star for the current prediction event
  star_hor_pos = radec2altaz(
    eq_coords=row['ICRS Star Coord at Epoch'], 
    obs=reference_center, 
    epoch=row['Epoch']
  )
  
  # Convert row to dataframe
  data = row.table.to_pandas()
  
  # Include moon illumination, horizontal coordinates and maximum duration in the dataframe
  data['Moon Illumination (%)'] = moonlight
  data['Star AZ (°)'] = star_hor_pos.az.deg
  data['Star ALT (°)'] = star_hor_pos.alt.deg
  data['Maximum Duration (s)'] = max_duration
  
  # Extract positions from SkyCoord objects
  data['Star RA (°)'] = data['ICRS Star Coord at Epoch'].apply(lambda x: x.ra.value)
  data['Star DEC (°)'] = data['ICRS Star Coord at Epoch'].apply(lambda x: x.dec.value)

  data['Body RA (°)'] = data['Geocentric Object Position'].apply(lambda x: x.ra.value)
  data['Body DEC (°)'] = data['Geocentric Object Position'].apply(lambda x: x.dec.value)
  
  # Organize dataframe
  output = data.rename(columns={
    "C/A": "C/A (arcsec)",
    "P/A": "P/A (°)",
    "Vel": "Shadow Velocity (km/s)",
    "Dist": "Body Distance (AU)",
    "G": "G (mag)",
    "M-G-T": "Moon-Star Separation (°)",
    "S-G-T": "Sun-Star Separation (°)",
    "GaiaDR3 Source ID": "GaiaDR3 Star ID",
    "Epoch": "Epoch (UTC)",
    "long": "Sub-Stellar Longitude (°)",
    "loct": "Sub-Stellar Time (hh:mm)"
  }).drop(columns=[
    'ICRS Star Coord at Epoch', 'Geocentric Object Position'
  ])[[
    "Epoch (UTC)",
    "G (mag)",
    'Moon Illumination (%)',
    "Moon-Star Separation (°)",
    "Sun-Star Separation (°)",
    'Star AZ (°)',
    'Star ALT (°)',
    "Star RA (°)",
    "Star DEC (°)",
    "Maximum Duration (s)",
    "Body RA (°)",
    "Body DEC (°)",
    "C/A (arcsec)",
    "P/A (°)",
    "Shadow Velocity (km/s)",
    "Body Distance (AU)",
    "GaiaDR3 Star ID",
    "Sub-Stellar Longitude (°)",
    "Sub-Stellar Time (hh:mm)"
  ]]
  
  # Save dataframe to output folder as a csv
  return output