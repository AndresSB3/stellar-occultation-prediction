from unittest.mock import patch

from main import main


# Function to build the settings for each test
def make_settings():
  return {
    'body': {'id': ['Ceres']},
    'epoch': 'example_epoch',
    'database': 'example_database',
    'ADS_key': '1234567890'
  }

# Function to mock all external functions
def main_with_mocks(settings, verbose, update):
  
  # Run main with mocks
  with (
    patch(
      "main.get_config",
      return_value=settings,
    ) as mock_config,
    patch(
      "main.default",
      return_value=settings,
    ) as mock_default,
    patch(
      "main.update_localdatabase",
    ) as mock_update,
    patch(
      "main.run",
    ) as mock_run
  ):
    main(verbose=verbose, update=update)
  
  # Return mocks in a dictionary
  return {
    "config": mock_config,
    "default": mock_default,
    "update": mock_update,
    "run": mock_run
  }

# Test update function in main with update=false
def test_main_update_false():
  
  # Fake settings and body
  fake_settings = make_settings()
  
  # Use mocks to not depend on external functions
  mocks = main_with_mocks(
    settings=fake_settings,
    verbose=False,
    update=False
  )
    
  # Config and default must be called once (default with the fake settings)
  mocks["config"].assert_called_once_with()
  mocks["default"].assert_called_once_with(settings=fake_settings)
  
  # Run must be called once with fake settings and verbose = false
  mocks["run"].assert_called_once_with(
    settings=fake_settings, 
    verbose=False
  )
  
  # The update function must not be called
  mocks["update"].assert_not_called()
  
# Test update function in main with update=True
def test_main_update_true():
  
  # Fake settings and body
  fake_settings = make_settings()
  
  # Use mocks to not depend on external functions
  mocks = main_with_mocks(
    settings=fake_settings, 
    verbose=False, 
    update=True
  )
    
  # Each mocked function must be called once with fake settings and verbose=False
  mocks["config"].assert_called_once_with()
  mocks["default"].assert_called_once_with(settings=fake_settings)
  mocks["run"].assert_called_once_with(
    settings=fake_settings, 
    verbose=False
  )
  
  # The update function must also be called once
  mocks["update"].assert_called_once_with()

def test_main_verbose():
  
  # Fake settings and body
  fake_settings = make_settings()
  
  # Use mocks to not depend on external functions
  mocks = main_with_mocks(
    settings=fake_settings,
    verbose=True,
    update=False
  )
    
  # Each mocked function must be called once
  mocks["config"].assert_called_once_with()
  mocks["default"].assert_called_once_with(settings=fake_settings)
  
  # Update must not be called
  mocks["update"].assert_not_called()
  
  # Run must be called once with verbose=True
  mocks["run"].assert_called_once_with(
    settings=fake_settings, 
    verbose=True
  )