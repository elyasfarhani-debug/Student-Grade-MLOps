pipeline {
    agent any
    environment {
        IMAGE_NAME = 'ghcr.io/elyasfarhani-debug/student-grade-api'
    }
    stages {
        stage('Installation') {
            steps {
                sh 'python3 -m venv .venv'
                sh '.venv/bin/pip install -r requirements.txt -r requirements-dev.txt'
            }
        }
        stage('Modele et tests') {
            steps {
                sh '.venv/bin/python -m ci.train_for_ci'
                sh '.venv/bin/python -m pytest -q'
            }
        }
        stage('Image Docker') {
            steps {
                sh 'docker build -f docker/Dockerfile -t $IMAGE_NAME:latest .'
            }
        }
        stage('Publication GHCR') {
            when { branch 'develop' }
            steps {
                withCredentials([usernamePassword(credentialsId: 'ghcr-credentials',
                        usernameVariable: 'GHCR_USER', passwordVariable: 'GHCR_TOKEN')]) {
                    sh 'echo "$GHCR_TOKEN" | docker login ghcr.io -u "$GHCR_USER" --password-stdin'
                    sh 'docker push $IMAGE_NAME:latest'
                }
            }
        }
    }
}
