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


# Main function
def run(settings, prediction_callback=None, verbose=False):
  
  # Extract settings data
  bodies = settings['body']['id']
  epoch = settings['epoch']
  database = settings['database']
  observer = settings['observer']
  
  # Loop through each observer
  for obs in observer:
    
    # Verbose mode message
    if verbose:
      print(f"Running for observer '{obs}'...")
  
    # Loop through each body for each observer
    for rock in bodies:
      
      # Verbose mode message
      if verbose:
        print(f"Generating ephemerides for {rock}...")
      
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
        print(f'Ephemerides extraction completed for {rock}.')
        print(f"{rock}'s diameter: {diameter}")
        print(f'Getting predictions for {rock} from {obs} in {epoch}...')
      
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
        print(topo_pred)
        print(f"Topocentric Prediction completed: {rock} - {obs}")
        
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
        
        # Compute moon illumination for the current prediction epoch
        moonlight = get_moonlight(topo_event_row['Epoch'])
        
        # Compute horizontal coordinates for the star for the current prediction event
        star_hor_pos = radec2altaz(topo_event_row['ICRS Star Coord at Epoch'], reference_center, topo_event_row['Epoch'])
        
        # Build a dataframe to present information including new coordinates and moonlight
        data = topo_event_row.table.to_pandas()
        data['Reference Center'] = obs
        data['Moon Illumination (%)'] = moonlight
        data['Horizontal Star Coord at Epoch'] = star_hor_pos
        
        # Present dataframe of the current topocentric event including moonlight and horizontal coordinates
        print("\nTopocentric Event Information:")
        print(data)
        
        # Verbose mode message
        if verbose:
          print(f"\nGetting geocentric prediction for {rock}:\n{topo_event_row['Epoch']}...")
        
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
          print(f"Geocentric Prediction completed: {rock}")
          print("Computing along-track and cross-track uncertainty...")
      
        # Compute along-track and cross-track uncertainty
        cross, along = get_unc(
          body_id=rock, 
          pred_row=topo_event_row, 
          database=settings['database'], 
          observer=obs
        )
        
        # Verbose mode message
        if verbose:
          print(f"Uncertainty computed for {rock} in {topo_event_row['Epoch']}.")
          print(f"Time of closest approach: {topo_event_row['Epoch']} ± {along}")
          print("Creating occultation map...")
      
        # Compute occultation map
        filename = f"{rock}-{obs}-{str(topo_event_row['Epoch']).replace(':', '-').replace(' ', '_')}.png"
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