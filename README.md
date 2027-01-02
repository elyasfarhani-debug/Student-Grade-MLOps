# Student Grade MLOps

Prediction de la note finale G3 (0-20) d'un eleve, sans utiliser G1 ni G2. Regression, 30 variables.

## La chaine
```mermaid
flowchart LR
  A[Donnees] --> B[Suivi MLflow] --> C[Registry + API] --> D[Docker] --> E[CI/CD] --> F[Kubernetes]
```

## Demarrage
```
pip install -r requirements.txt -r requirements-dev.txt
python -m ci.train_for_ci
python -m pytest -q
uvicorn api.app:app --port 8000
```
Avec Docker : `docker compose -f docker/docker-compose.yml up --build -d`, puis enregistrer le modele avec
`python training/train_mlflow.py` et donner l'alias `champion` a la version retenue.
