"""Train the FD002 or FD004 condition-standardized model."""
import fd001_gradient_boosting as experiment
from condition_window_cv import main

if __name__ == '__main__':
    main(experiment)
