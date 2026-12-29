# Azure Machine Learning & MLOps
## 01. Configuration de l'environnement et prise en main d'Azure ML

**Objectif :** préparer un environnement de développement, connecter Python à Azure ML, explorer les ressources du Workspace et préparer le premier entraînement d'un modèle dans le cloud.

---

# 1. Architecture générale

Azure Machine Learning (Azure ML) est une plateforme cloud permettant de gérer le cycle de vie des modèles de Machine Learning : développement, entraînement, suivi des expériences, versionnement et déploiement.

### 1.1. Les principaux composants

| Composant | Rôle |
|---|---|
| Azure Subscription | Abonnement donnant accès aux services Azure |
| Resource Group | Regroupement logique des ressources |
| Workspace | Espace central de gestion des projets ML |
| Compute | Ressources matérielles pour exécuter le code |
| Environment | Environnement logiciel et dépendances |
| Dataset / Data Asset | Données utilisées pour les projets |
| Job | Exécution d'une tâche ML |
| MLflow | Suivi des expériences |
| Model Registry | Enregistrement et versionnement des modèles |

### 1.2. Architecture de travail

Nous allons utiliser deux environnements complémentaires :

**Environnement local (Mac)**

- Développement Python.
- Gestion du projet et des fichiers.
- Installation du SDK Azure.
- Authentification et communication avec Azure.

**Environnement Cloud (Azure ML)**

- Exécution des notebooks.
- Préparation des données.
- Entraînement des modèles.
- Suivi des expériences.
- Stockage des modèles.

L'objectif est progressivement de passer d'un développement local à des entraînements exécutés et suivis dans le cloud.

---

# 2. Création de l'infrastructure Azure ML

## 2.1. Vérifier l'abonnement Azure

Avant de créer des ressources, vérifier que l'abonnement Azure est actif.

Un abonnement permet d'accéder aux services Azure et de gérer leur facturation.

## 2.2. Créer un Resource Group

Le Resource Group permet de regrouper les ressources associées à un même projet.

**Configuration utilisée :**

| Paramètre | Valeur |
|---|---|
| Resource Group | `rg-mlops-learning` |
| Région | Selon la configuration Azure |

**Pourquoi ?**

Centraliser les ressources facilite leur gestion, leur suivi et leur suppression éventuelle.

## 2.3. Créer le Workspace Azure ML

Le Workspace est l'espace central dans lequel seront gérés les différents éléments de notre projet.

**Configuration utilisée :**

| Paramètre | Valeur |
|---|---|
| Workspace | `aml-mlops-lab` |
| Resource Group | `rg-mlops-learning` |

**Pourquoi ?**

Le Workspace centralise les expériences, environnements, ressources de calcul, jobs et modèles.

---

# 3. Création des ressources de calcul

Une ressource de calcul fournit la puissance matérielle nécessaire pour exécuter les programmes.

Azure ML propose notamment deux types de ressources.

## 3.1. Compute Instance

Une machine virtuelle personnelle destinée au développement et à l'expérimentation.

Utilisations :
- Exécuter des notebooks Jupyter.
- Développer des modèles ML.
- Tester des scripts Python.
- Installer des bibliothèques.

**Création :**

1. Ouvrir Azure ML Studio.
2. Accéder au Workspace `aml-mlops-lab`.
3. Aller dans `Compute`.
4. Sélectionner `Compute instances`.
5. Cliquer sur `New`.
6. Choisir une configuration matérielle.
7. Lancer la création.
8. Attendre le statut `Running`.

**Pourquoi ?**

La Compute Instance constitue notre environnement de développement directement dans Azure.

### Configuration obtenue

| Ressource | Valeur |
|---|---|
| CPU | 2 vCPU |
| RAM | 14,66 Go |
| GPU | Non disponible |
| Système | Linux x86_64 |

Cette configuration est suffisante pour les premiers projets de Machine Learning classique.

## 3.2. Compute Cluster

Un ensemble de ressources de calcul destiné principalement à l'exécution des jobs.

Caractéristiques :
- Entraînements à la demande.
- Possibilité de mise à l'échelle automatique.
- Exécution de plusieurs jobs.
- Possibilité de réduire le nombre de machines à zéro lorsque le cluster est inutilisé.

**Pourquoi ?**

Dans un environnement industriel, on évite généralement d'utiliser une machine de développement pour tous les entraînements.

On développe sur une Compute Instance et on soumet les entraînements à un Compute Cluster.

## 3.3. Comparaison

| Critère | Compute Instance | Compute Cluster |
|---|---|---|
| Usage | Développement | Entraînement |
| Jupyter | Oui | Pas son usage principal |
| Exécution de jobs | Possible | Usage privilégié |
| Scaling automatique | Non | Oui |
| Facturation | Selon utilisation et état | Selon les ressources utilisées |

**Bonne pratique :** arrêter les Compute Instances lorsqu'elles ne sont plus utilisées et configurer les clusters avec une mise à l'échelle adaptée aux besoins.

---

# 4. Configuration et vérification de l'environnement Python

Avant de commencer un projet ML, il faut vérifier l'environnement d'exécution.

## 4.1. Ouvrir Jupyter Notebook

Depuis Azure ML Studio :

1. Aller dans `Compute`.
2. Sélectionner `Compute instances`.
3. Vérifier que la machine est `Running`.
4. Ouvrir Jupyter depuis la section `Applications`.
5. Créer un notebook Python.

## 4.2. Vérifier Python et le système

```python
import sys
import platform

print("Python:", sys.version)
print("Platform:", platform.platform())
```

**Résultat obtenu :**

| Élément | Valeur |
|---|---|
| Python | 3.10.0 |
| Système | Linux |
| Architecture | x86_64 |

**Pourquoi ?**

Les versions de Python et du système permettent de vérifier la compatibilité des bibliothèques et de faciliter la reproduction du projet.

## 4.3. Vérifier les bibliothèques ML

```python
import numpy as np
import pandas as pd
import sklearn
import torch

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("PyTorch:", torch.__version__)
```

**Résultats obtenus :**

| Bibliothèque | Version |
|---|---|
| NumPy | 2.2.6 |
| Pandas | 2.3.3 |
| Scikit-learn | 1.7.2 |
| PyTorch | 2.14.1+cu130 |

**Rôle des bibliothèques :**

- `numpy` : calcul numérique et manipulation de tableaux.
- `pandas` : manipulation et préparation des données.
- `scikit-learn` : algorithmes de Machine Learning et évaluation.
- `torch` : Deep Learning et réseaux de neurones.

## 4.4. Vérifier les ressources matérielles

```python
import os
import psutil
import torch

print("Nombre de CPU :", os.cpu_count())

print(
    "RAM totale (GB) :",
    round(psutil.virtual_memory().total / 1e9, 2)
)

print("GPU disponible :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))
    print("Nombre de GPU :", torch.cuda.device_count())
```

**Résultats obtenus :**

| Ressource | Valeur |
|---|---|
| CPU | 2 |
| RAM | 14,66 Go |
| GPU CUDA | False |

**Pourquoi ?**

Cette vérification permet d'adapter les modèles et les entraînements aux ressources disponibles.

Attention : PyTorch peut être compilé avec le support CUDA sans qu'un GPU soit effectivement accessible.

---

# 5. Installation et rôle des bibliothèques Azure

Pour communiquer avec Azure ML depuis Python, nous utiliserons trois bibliothèques principales.

## 5.1. `azure-ai-ml` : piloter Azure Machine Learning

**Rôle : gestion des ressources et des jobs.**

Cette bibliothèque constitue l'interface Python permettant d'interagir avec Azure ML.

Elle permet notamment de :
- Se connecter à un Workspace.
- Consulter les ressources disponibles.
- Créer des environnements.
- Définir et soumettre des jobs.
- Gérer les modèles.

Installation :

```bash
pip install azure-ai-ml
```

Exemple :

```python
from azure.ai.ml import MLClient

ml_client = MLClient(
    credential=credential,
    subscription_id="SUBSCRIPTION_ID",
    resource_group_name="rg-mlops-learning",
    workspace_name="aml-mlops-lab"
)
```

`MLClient` est notre interface Python pour piloter Azure ML.

Exemple de soumission d'un job :

```python
job = ml_client.jobs.create_or_update(
    job_definition
)

print(job.name)
```

`job_definition` représente un job préalablement défini avec le SDK.

**À retenir :** `azure-ai-ml` répond à la question : comment piloter Azure ML depuis Python ?

Documentation : https://learn.microsoft.com/en-us/python/api/overview/azure/ai-ml-readme

## 5.2. `azure-identity` : gérer l'authentification

**Rôle : sécurité et identité.**

Azure doit savoir qui effectue une opération et si cette personne possède les autorisations nécessaires.

Par exemple, avant de créer un job, Azure doit vérifier :
- L'identité de l'utilisateur.
- Les autorisations associées à cette identité.
- L'accès à l'abonnement et au Workspace.

Installation :

```bash
pip install azure-identity
```

Utilisation :

```python
from azure.identity import DefaultAzureCredential

credential = DefaultAzureCredential()
```

`DefaultAzureCredential` essaie différents mécanismes d'authentification disponibles dans l'environnement.

Dans notre cas, nous utiliserons notamment l'identité obtenue avec :

```bash
az login
```

**Attention :** l'authentification ne donne pas automatiquement toutes les autorisations. Celles-ci dépendent des rôles attribués au compte dans Azure (RBAC).

**À retenir :** `azure-identity` répond à la question : qui suis-je auprès d'Azure et avec quelle identité puis-je me connecter ?

Documentation : https://learn.microsoft.com/en-us/python/api/overview/azure/identity-readme

## 5.3. `azureml-mlflow` : suivre les expériences ML

**Rôle : Experiment Tracking.**

Cette bibliothèque assure l'intégration entre MLflow et Azure Machine Learning.

Lorsqu'on entraîne plusieurs modèles avec différentes configurations, il faut pouvoir retrouver :
- Les hyperparamètres.
- Les métriques.
- Les modèles entraînés.
- Les fichiers produits.
- Les différentes exécutions (*runs*).

Exemple de comparaison :

| Expérience | n_estimators | max_depth | Accuracy |
|---|---:|---:|---:|
| 1 | 100 | 5 | 0,94 |
| 2 | 200 | 10 | 0,96 |
| 3 | 300 | 15 | 0,95 |

Installation :

```bash
pip install azureml-mlflow
```

Exemple :

```python
import mlflow

mlflow.log_param("n_estimators", 200)
mlflow.log_param("max_depth", 10)

mlflow.log_metric("accuracy", 0.96)
mlflow.log_metric("f1_score", 0.95)
```

Enregistrement d'un modèle :

```python
mlflow.sklearn.log_model(
    sk_model=model,
    name="random_forest"
)
```

Dans un job Azure ML configuré avec le tracking MLflow, ces informations peuvent être consultées dans Azure ML Studio.

**À retenir :** `azureml-mlflow` permet de connecter MLflow aux fonctionnalités de suivi expérimental d'Azure ML.

Documentation : https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-mlflow

## 5.4. Comment ces bibliothèques travaillent ensemble ?

| Bibliothèque | Fonction |
|---|---|
| `azure-ai-ml` | Gestion des ressources et des jobs |
| `azure-identity` | Authentification et identité |
| `azureml-mlflow` | Suivi des expériences ML |

Schéma conceptuel :

```text
              Code Python
                   |
          +--------+--------+
          |        |        |
     azure-ai-ml  azure-identity  MLflow
          |        |        |
          |        |   azureml-mlflow
          |        |        |
          +--------+--------+
                   |
          Azure Machine Learning
                   |
       Workspace / Compute / Jobs
                   |
          Experiments / Models
```

**Nuance importante :** ces bibliothèques ne sont pas nécessairement appelées dans cet ordre. MLflow peut être utilisé directement dans le script d'entraînement tandis que le SDK Azure ML sert à soumettre et gérer le job.

---

# 6. Préparation du projet local

Avant de lancer les entraînements, il est préférable d'organiser le code dans un dossier de projet.

## 6.1. Créer l'environnement Conda sur Mac

```bash
conda create -n azureml-mlops python=3.11 -y

conda activate azureml-mlops
```

L'utilisation d'un environnement dédié permet d'isoler les dépendances du projet.

## 6.2. Installer les bibliothèques

```bash
pip install azure-ai-ml
pip install azure-identity
pip install azureml-mlflow
pip install mlflow
pip install numpy pandas scikit-learn
```

## 6.3. Vérifier les installations

```bash
python -c "import azure.ai.ml; print('Azure ML SDK OK')"

python -c "import azure.identity; print('Azure Identity OK')"

python -c "import mlflow; print('MLflow OK')"

python -c "import sklearn; print('Scikit-learn OK')"
```

## 6.4. Organiser le dossier de projet

```bash
mkdir -p azureml-mlops-lab/{src,data,outputs,docs}

cd azureml-mlops-lab
```

Structure :

```text
azureml-mlops-lab/
│
├── src/
│   └── train.py
│
├── data/
│
├── outputs/
│
├── docs/
│
└── requirements.txt
```

| Dossier | Fonction |
|---|---|
| `src/` | Scripts Python |
| `data/` | Données du projet |
| `outputs/` | Résultats et artefacts |
| `docs/` | Documentation |
| `requirements.txt` | Dépendances Python |

Pour enregistrer les dépendances :

```bash
pip freeze > requirements.txt
```

---

# 7. Authentification auprès d'Azure

Pour que notre Mac puisse communiquer avec Azure, nous devons établir une authentification.

## 7.1. Installer Azure CLI

Sur Mac avec Homebrew :

```bash
brew install azure-cli
```

Azure CLI est un outil en ligne de commande permettant de gérer les ressources Azure.

## 7.2. Se connecter à Azure

```bash
az login
```

Cette commande ouvre le processus d'authentification auprès de Microsoft.

## 7.3. Vérifier l'abonnement

```bash
az account show
```

Pour afficher uniquement les informations essentielles :

```bash
az account show \
    --query "{subscription:name, id:id, state:state}" \
    -o table
```

Si plusieurs abonnements sont disponibles :

```bash
az account set --subscription "TON_SUBSCRIPTION_ID"
```

**Pourquoi ?**

Cette étape permet de s'assurer que les opérations seront effectuées sur le bon abonnement Azure.

## 7.4. Vérifier le Workspace avec Azure CLI

Installer l'extension Azure ML si nécessaire :

```bash
az extension add --name ml
```

Puis :

```bash
az ml workspace show \
    --name aml-mlops-lab \
    --resource-group rg-mlops-learning
```

Cette commande permet de vérifier que le Workspace est accessible depuis Azure CLI.

---

# 8. Connexion au Workspace depuis Python

Nous allons maintenant utiliser le SDK Python pour communiquer directement avec Azure ML.

## 8.1. Créer le client Azure ML

Créer un fichier `connect_azure.py` à la racine du projet.

```python
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

# Informations du Workspace
SUBSCRIPTION_ID = "TON_SUBSCRIPTION_ID"
RESOURCE_GROUP = "rg-mlops-learning"
WORKSPACE_NAME = "aml-mlops-lab"

# Authentification
credential = DefaultAzureCredential()

# Création du client Azure ML
ml_client = MLClient(
    credential=credential,
    subscription_id=SUBSCRIPTION_ID,
    resource_group_name=RESOURCE_GROUP,
    workspace_name=WORKSPACE_NAME
)

# Interrogation réelle du Workspace
workspace = ml_client.workspaces.get(WORKSPACE_NAME)

print("\nConnexion Azure ML réussie !")
print("Nom :", workspace.name)
print("Région :", workspace.location)
print("Resource Group :", workspace.resource_group)
```

Remplacer `TON_SUBSCRIPTION_ID` par l'identifiant réel de l'abonnement.

Exécution :

```bash
python connect_azure.py
```

## 8.2. Comprendre le fonctionnement

Deux opérations importantes :

**1. Création du client**

```python
ml_client = MLClient(...)
```

Cette opération construit l'interface permettant d'interagir avec Azure ML.

Elle ne vérifie pas nécessairement immédiatement la connexion.

**2. Interrogation du Workspace**

```python
workspace = ml_client.workspaces.get(WORKSPACE_NAME)
```

Cette opération effectue une véritable requête auprès d'Azure.

Si elle réussit, nous avons confirmé que l'authentification et l'accès au Workspace fonctionnent.

## 8.3. Comprendre les éventuelles erreurs

| Erreur | Cause probable | Solution |
|---|---|---|
| `CredentialUnavailableError` | Authentification introuvable | Relancer `az login` |
| `ClientAuthenticationError` | Problème de jeton | Vérifier le compte connecté |
| `AuthorizationFailed` | Permissions insuffisantes | Vérifier les rôles RBAC |
| `ResourceNotFound` | Mauvais nom ou Resource Group | Vérifier les informations du Workspace |
| `ModuleNotFoundError` | Mauvais environnement Python | Vérifier Conda et les installations |

Pour les autorisations, vérifier les rôles RBAC associés au compte. Le rôle Azure ML Data Scientist permet notamment d'effectuer des opérations courantes de travail en Machine Learning. Certaines opérations d'administration nécessitent des permissions supplémentaires.

**À retenir :** avoir exécuté `az login` ne garantit pas que toutes les opérations Python seront autorisées.

---

# 9. Explorer le Workspace depuis Python

Une fois la connexion validée, nous pouvons consulter les ressources disponibles.

## 9.1. Lister les environnements

```python
environments = ml_client.environments.list()

print("=== ENVIRONNEMENTS ===")

for env in environments:
    print(
        f"Nom : {env.name} | "
        f"Version : {env.version}"
    )
```

Un environnement contient les dépendances logicielles nécessaires à l'exécution du code : Python, Scikit-learn, PyTorch, MLflow, etc.

Azure ML utilise ces environnements pour construire les conteneurs d'exécution des jobs.

## 9.2. Lister les ressources de calcul

```python
computes = ml_client.compute.list()

print("=== RESSOURCES DE CALCUL ===")

for compute in computes:
    print(
        f"Nom : {compute.name} | "
        f"Type : {compute.type} | "
        f"Taille : {getattr(compute, 'size', 'N/A')} | "
        f"État : {getattr(compute, 'provisioning_state', 'N/A')}"
    )
```

Cette commande permet de consulter les ressources de calcul associées au Workspace.

## 9.3. Comprendre les méthodes du SDK

| Méthode | Fonction |
|---|---|
| `list()` | Récupérer les ressources disponibles |
| `get()` | Récupérer une ressource précise |
| `create_or_update()` | Créer ou mettre à jour une ressource |
| `begin_delete()` | Demander la suppression d'une ressource |

## 9.4. Vérification dans Azure ML Studio

Les mêmes ressources peuvent être consultées depuis l'interface graphique :

- `Environments` : environnements logiciels.
- `Compute` : ressources de calcul.
- `Jobs` : exécutions réalisées.
- `Models` : modèles enregistrés.

---

# 10. Comprendre les environnements disponibles

Lors de notre exploration, nous avons trouvé les environnements suivants :

| Environnement | Utilisation |
|---|---|
| `AzureML-AI-Studio-Development` | Développement dans Azure ML Studio |
| `AzureML-ACPT-pytorch-1.13-py38-cuda11.7-gpu` | PyTorch 1.13, Python 3.8, GPU |
| `AzureML-ACPT-pytorch-1.12-py38-cuda11.6-gpu` | PyTorch 1.12, Python 3.8, GPU |
| `AzureML-ACPT-pytorch-1.12-py39-cuda11.6-gpu` | PyTorch 1.12, Python 3.9, GPU |

Les environnements ACPT sont des environnements préconfigurés orientés Deep Learning.

### Pourquoi `Version : None` ?

Ce résultat n'est pas nécessairement une anomalie.

Azure ML distingue les environnements enregistrés dans le Workspace et les environnements référencés depuis certains catalogues ou registres.

Il faudra examiner leur origine et leur disponibilité avant de les réutiliser.

### Quel environnement choisir ?

Pour notre projet Random Forest, nous allons créer un environnement personnalisé.

Configuration envisagée :

- Python 3.11.
- Scikit-learn.
- Pandas.
- NumPy.
- MLflow.

**Pourquoi ?**

La définition explicite des dépendances facilite la reproductibilité des expériences.

---

# 11. Préparer notre premier entraînement cloud

## 11.1. Projet fil rouge

Nous utiliserons le dataset **Breast Cancer Wisconsin** pour construire un modèle de classification des tumeurs.

Objectif : prédire la classe d'une tumeur à partir de caractéristiques mesurées.

Modèle : Random Forest avec Scikit-learn.

## 11.2. Les trois notions fondamentales

| Élément | Rôle |
|---|---|
| Environment | Définit l'environnement logiciel |
| Compute | Définit les ressources matérielles |
| Job | Définit l'exécution concrète du programme |

Schéma :

```text
              Script Python
                train.py
                   |
          +--------+--------+
          |                 |
      Environment         Compute
      Dépendances       CPU / GPU
          |                 |
          +--------+--------+
                   |
               Azure ML
                   |
                CommandJob
                   |
              Entraînement
                   |
                MLflow
                   |
           Métriques / Modèle
```

## 11.3. Comprendre CommandJob

Un `CommandJob` permet de demander à Azure ML d'exécuter un script Python dans un environnement donné, sur une ressource de calcul donnée.

Exemple :

```python
from azure.ai.ml import command

job = command(
    code="./src",
    command="python train.py",
    environment="azureml:sklearn-env:1",
    compute="cpu-cluster",
    experiment_name="first-mlops-experiment"
)

returned_job = ml_client.jobs.create_or_update(job)

print("Job soumis :", returned_job.name)
```

Ce code est illustratif : il faudra préalablement créer l'environnement `sklearn-env` et le cluster `cpu-cluster`.

Pour notre premier entraînement, nous utiliserons un cluster CPU minimal, avec une mise à l'échelle à zéro après utilisation, si les quotas le permettent.

**Pourquoi CommandJob ?**

Il permet de séparer le code de l'infrastructure et de rendre les entraînements reproductibles et exécutables à distance.

---

# 12. Architecture cible du projet

Notre objectif est de construire progressivement le workflow suivant :

```text
              DONNÉES
                 |
                 v
          DATA PREPARATION
                 |
                 v
           ENVIRONMENT
          Python / sklearn
                 |
                 v
            COMPUTE
              CPU
                 |
                 v
            COMMAND JOB
             train.py
                 |
                 v
             RANDOM FOREST
                 |
                 v
           MLFLOW TRACKING
          /       |       \
     Parameters Metrics Artifacts
                 |
                 v
           MODEL REGISTRY
                 |
                 v
              DEPLOYMENT
                 |
                 v
             ENDPOINT
```

---

# 13. État d'avancement

## Infrastructure

- [x] Abonnement Azure créé et accessible.
- [x] Resource Group créé.
- [x] Workspace `aml-mlops-lab` créé.
- [x] Compute Instance créée.
- [x] Accès à Jupyter Notebook.

## Environnement Python

- [x] Vérification de Python.
- [x] Vérification des bibliothèques ML.
- [x] Vérification CPU / RAM / GPU.
- [ ] Vérification de MLflow.
- [ ] Vérification du SDK Azure ML dans l'environnement d'exécution.

## Connexion et exploration

- [ ] Installation du SDK Azure sur le Mac.
- [ ] Installation d'Azure CLI.
- [ ] Authentification avec `az login`.
- [ ] Connexion Python avec `MLClient`.
- [ ] Exploration des environnements.
- [ ] Exploration des ressources de calcul.

## Premier projet MLOps

- [ ] Préparation du dataset Breast Cancer Wisconsin.
- [ ] Création d'un environnement personnalisé.
- [ ] Création d'un Compute Cluster.
- [ ] Écriture de `train.py`.
- [ ] Soumission du premier `CommandJob`.
- [ ] Suivi avec MLflow.
- [ ] Enregistrement du modèle.
- [ ] Déploiement d'un endpoint.

---

# 14. Bonnes pratiques à retenir

1. Vérifier les versions de Python et des bibliothèques avant chaque projet.
2. Isoler les dépendances avec un environnement Conda ou un environnement Azure ML.
3. Documenter les versions utilisées dans `requirements.txt`.
4. Séparer le code, les données et les résultats.
5. Ne jamais placer ses identifiants ou secrets directement dans le code.
6. Utiliser Azure Identity pour l'authentification.
7. Séparer les ressources de développement et d'entraînement.
8. Utiliser MLflow pour suivre et comparer les expériences.
9. Versionner les modèles et conserver les artefacts nécessaires à leur reproduction.
10. Arrêter les ressources de calcul inutilisées pour maîtriser les coûts.

---

**Objectif final :** maîtriser le cycle de vie complet d'un modèle de Machine Learning avec Azure ML, de la préparation des données jusqu'au déploiement en production.
