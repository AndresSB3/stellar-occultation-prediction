from sora import Body

from occultations.core.context import get_moonlight, radec2altaz
from occultations.core.diameter import handle_diameter
from occultations.core.eph import get_eph
from occultations.core.ephem_table import EphemTable
from occultations.core.prediction import (
  get_geocentric_prediction,
  get_topocentric_predictions,
)
from occultations.core.serialization import prediction_table_to_dict
from occultations.core.unc import get_unc


# Helper function to build dataframe for output csv
def build_csv(row, reference_center, diameter):
  
  # Compute maximum duration using the diameter and the shadow velocity
  if isinstance(diameter, (float, int)) and not isinstance(diameter, bool):
    max_duration = abs(diameter / row['Vel'])
  elif (
    isinstance(diameter, (list, tuple)) and 
    all(
      isinstance(x, (float, int)) and 
      not isinstance(x, (bool)) 
      for x in diameter
    )
  ):
    max_duration = abs(diameter[0] / row['Vel'])
  else:
    raise TypeError("Diameter must be a list with upper and lower ranges of possible diameters or a value.")
  
  # Compute moon illumination for the current prediction epoch
  moonlight = get_moonlight(row['Epoch'])
  
  # Compute horizontal coordinates for the star for the current prediction event
  star_hor_pos = radec2altaz(row['ICRS Star Coord at Epoch'], reference_center, row['Epoch'])
  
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

# Main function
def run(settings, prediction_callback=None, verbose=False):
  
  # Extract settings data
  bodies = settings['body']['id']
  epoch = settings['epoch']
  database = settings['database']
  observer = settings['observer']
  star_catalog = settings['star_catalog']
  
  # Loop through each observer
  for obs in observer:
    
    # Verbose mode message
    if verbose:
      print(f"\nRunning for observer '{obs}'...")
  
    # Loop through each body for each observer
    for rock in bodies:
      
      # Verbose mode message
      if verbose:
        print(f"\nGenerating ephemerides for {rock}...")
      
      # Get ephemerides from the corresponding database
      eph = get_eph(
        body=rock, 
        epoch=epoch, 
        database=database, 
        obs_id=obs, 
        verbose=verbose
      )
      
      # Instantiate ephemerides to EphemTable
      eph_table = EphemTable(
        table=eph, 
        name=rock
      )
      
      # Instantiate the body with SORA
      body = Body(rock)
      
      # Check if it has a diameter available in the body class, if not, find one in ADS or estimate a range based on the orbital family
      diameter = handle_diameter(
        body=body, 
        token=settings['ADS_key']
      )
      
      # Verbose mode message
      if verbose:
        print(f'\nEphemerides extraction completed for {rock}.')
        print(f"{rock}'s diameter: {diameter}")
        print(f'\nGetting predictions for {rock} from {obs} in {epoch}...\n')
      
      # Generate topocentric predictions for the current body-observer combination
      topo_pred, reference_center = get_topocentric_predictions(
        eph=eph_table, 
        epoch=epoch, 
        obs=obs, 
        diameter=diameter, 
        limit_magnitude=settings['limit_magnitude'], 
        verbose=verbose
      )
      
      # Verbose mode message
      if verbose:
        print(f"\n{topo_pred}\n")
        print(f"Topocentric Prediction completed: {rock} - {obs}.")
        
      # Check if we should send the prediction to the UI
      if prediction_callback is not None:
        
        # Serialize or convert the prediction table to a readable combination of lists and dictionaries
        pred_serial = prediction_table_to_dict(pred=topo_pred, body=rock, obs=obs)
        
        # Send prediction callback
        prediction_callback({
          "data": pred_serial,
          "table": topo_pred
        })
        
        print("Prediction callback completed.")
        
      # Compute geocentric prediction for future occultation map generation
      
      # If no occultation events are found, skip to the next iteration
      if len(topo_pred) == 0:
        
        # Verbose mode message
        if verbose:
          print(f"No occultation events found for {rock} from {obs}.")
          
        # Skip to the next iteration
        continue
      
      # If at least one occultation event is found, continue
      
      # Loop through all topocentric predictions
      for topo_event_row in topo_pred:
        
        # Verbose mode message
        if verbose:
          print(f"\nSaving topocentric prediction data for {rock} to output folder...")
        
        # Build a dataframe with current row data for output folder
        data = build_csv(topo_event_row, reference_center, diameter)
        data.to_csv(f"output/{rock}-{obs}-{topo_event_row['Epoch'].jyear_str}.csv", index=False, encoding='utf-8-sig')
        
        # Verbose mode message
        if verbose:
          print("Data saved.")
          print(f"\nGetting geocentric prediction for {rock}:\n{topo_event_row['Epoch']}...\n")
        
        # Compute geocentric prediction for the current topocentric prediction row
        geo_event_row = get_geocentric_prediction(
          body_id=rock, 
          event_row=topo_event_row,
          diameter=diameter, 
          settings=settings, 
          verbose=verbose
        )
      
        # Verbose mode message
        if verbose:
          print(f"Geocentric Prediction completed: {rock}.")
          print("\nComputing along-track and cross-track uncertainty...")
      
        # Compute along-track and cross-track uncertainty
        cross, along = get_unc(
          body_id=rock, 
          pred_row=topo_event_row, 
          database=settings['database'], 
          observer=obs,
          star_catalog=star_catalog
        )
        
        # Verbose mode message
        if verbose:
          print(f"Uncertainty computed for {rock} in {topo_event_row['Epoch']}.")
          print(f"Time of closest approach: {topo_event_row['Epoch']} ± {along}\n")
          print("Creating occultation map...")
      
        # Compute occultation map
        filename = f"{rock}-{obs}-{str(topo_event_row['Epoch']).replace(':', '-').replace(' ', '_')}"
        geo_event_row.plot_occ_map(
          path="output/", 
          nameimg=filename, 
          error=cross.value,
          mapstyle=2,
          ercolor="red"
        )
        
        # Verbose mode message
        if verbose:
          print("Occultation map saved to output folder.")
  
  # Verbose mode message
  if verbose:
    print("Finished process.")