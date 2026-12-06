#Run Deployment
from .promote_best_model import main as promote_best_model
from .export_serving_model import main as export_serving_model

def main():
    run_id, version = promote_best_model()
    export_serving_model(version=version)

if __name__ == "__main__":
    main()