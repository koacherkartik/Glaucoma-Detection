from gui.dashboard import launch_app
from inference.prediction import load_models
from utils.config import load_config

def main():
    config = load_config()
    models = load_models(config["model_path"])
    launch_app(models)

if __name__ == "__main__":
    main()
