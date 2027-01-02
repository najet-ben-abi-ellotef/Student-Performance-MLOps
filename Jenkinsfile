pipeline {
    agent any

    environment {
        IMAGE_NAME = 'ghcr.io/najet-ben-abi-ellotef/student-performance-api'
    }

    stages {

        stage('Checkout') {
            steps {
                echo 'Recuperation du projet depuis GitHub'
                checkout scm
            }
        }

        stage('Installation') {
            steps {
                echo 'Installation des dependances Python'
                sh '''
                    python3 -m venv .venv-jenkins
                    .venv-jenkins/bin/python -m pip install --upgrade pip
                    .venv-jenkins/bin/pip install -r requirements.txt
                '''
            }
        }

        stage('Tests') {
            steps {
                echo 'Execution des tests API'
                sh '''
                    .venv-jenkins/bin/python -m pytest tests/ -v --junitxml=rapport.xml
                '''
            }

            post {
                always {
                    junit testResults: 'rapport.xml', allowEmptyResults: true
                }
            }
        }

        stage('Build Docker') {
            steps {
                echo 'Construction de image Docker'
                sh '''
                    docker build \
                        -f docker/Dockerfile \
                        -t ${IMAGE_NAME}:${BUILD_NUMBER} \
                        -t ${IMAGE_NAME}:latest \
                        .
                '''
            }
        }

        stage('Publish GHCR') {
            when {
                branch 'develop'
            }

            steps {
                echo 'Publication de image sur GitHub Container Registry'

                withCredentials([
                    usernamePassword(
                        credentialsId: 'github-pat',
                        usernameVariable: 'GHCR_USER',
                        passwordVariable: 'GHCR_TOKEN'
                    )
                ]) {
                    sh '''
                        set +x
                        echo "$GHCR_TOKEN" | docker login ghcr.io \
                            -u "$GHCR_USER" \
                            --password-stdin

                        docker push ${IMAGE_NAME}:${BUILD_NUMBER}
                        docker push ${IMAGE_NAME}:latest

                        docker logout ghcr.io
                    '''
                }
            }
        }
    }

    post {
        success {
            echo 'Pipeline Jenkins termine avec succes.'
        }

        failure {
            echo 'Pipeline Jenkins en echec. Consulter les logs.'
        }

        always {
            echo 'Fin de execution du pipeline.'
        }
    }
}