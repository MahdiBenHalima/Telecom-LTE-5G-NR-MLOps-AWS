# Raccordement Lambda et SageMaker en simulation

Le handler est `lambda_function.lambda_handler`. Le paquet Lambda doit placer
`lambda_v4/lambda_function.py`, `lambda_v4/simulation_workflow.py` et
`src/sagemaker/validate_incoming_batch.py` à la racine du ZIP, avec les
dépendances du validateur compatibles avec le runtime Lambda. Prévoir assez de
mémoire, de temps et de stockage temporaire pour traiter les deux CSV.

Déployer d'abord sur une fonction de test avec `DRY_RUN=false`, `DDB_TABLE`
pointant vers une table de test à clé primaire texte `batch_id`, et
`SIMULATION_PIPELINE_VERSION` fixée à la version du pipeline à tester.
Activer la livraison S3 vers EventBridge et ajouter deux règles :

- `aws.s3` / `Object Created` pour le bucket du validateur et les manifestes sous
  `datasets/incoming/`. Publier le manifeste après les deux CSV. Le handler
  filtre les clés de manifeste et vérifie la politique de simulation.
- `aws.sagemaker` / `SageMaker Model Building Pipeline Execution Status Change`
  pour le pipeline `RadioLTEAndNRSimulationPipeline` et les états
  `Succeeded`, `Failed`, `Stopped` et `CompletedWithFailures`.

Le rôle Lambda doit pouvoir lire les fichiers entrants, écrire et relire les
snapshots validés, lire/insérer/mettre à jour la table de test, démarrer le
pipeline de simulation et décrire ses exécutions. Le rôle de traitement
SageMaker doit pouvoir lire `datasets/validated-simulation/`. Protéger ce
préfixe contre l'écrasement et la suppression pour la durée d'une exécution.
Les écritures de la Lambda sont conditionnelles et accompagnées d'une somme
SHA-256. Configurer une destination d'échec pour les invocations Lambda et
prévoir le rejeu des événements qui épuisent les tentatives.

En cas de reprise sur `START_PENDING`, rejouer l'événement de manifeste.
La version, les entrées et le jeton SageMaker sont repris de DynamoDB.
Vérifier sur AWS qu'un seul ARN a été créé après deux livraisons concurrentes.
Après la fin, vérifier l'état terminal et la décision dans la même ligne.
En cas de succès, la décision de ce flux de simulation est de conserver
les champions. La comparaison des métriques et la promotion relèvent d'une
étape distincte.

## Comparaison indépendante après SageMaker

La règle terminale cible aussi une Lambda Python 3.12 avec le handler
`comparison_handler.lambda_handler`. Le paquet de comparaison inclut
`src/feature_engineering.py`, les modules importés de `src/sagemaker` et
les dépendances Linux x86-64 de NumPy, pandas, SciPy, scikit-learn, XGBoost CPU,
joblib, threadpoolctl, narwhals et cloudpickle. Configurer `DDB_TABLE`,
`MODEL_BUCKET` et `SIMULATION_DATA_BUCKET`. Déposer le ZIP public Zenodo
`Dataset_01.zip` sous `evaluation/zenodo/` dans le bucket de simulation.

Le handler retrouve les artefacts de l'exécution SageMaker, vérifie la
provenance du lot et compare sur le jeu Zenodo figé. Les simulations issues
d'une autre source historique et les champions dont la provenance n'a pas
été auditée nécessitent une nouvelle vérification avant comparaison.
La décision et les métriques sont écrites une fois par exécution dans
DynamoDB, sous la clé `simulation-holdout#<ARN>`. Le flux de simulation
enregistre la conservation des champions et les résultats des seuils.

## Promotion pilotée par EventBridge en environnement de test

La table de simulation utilise DynamoDB Streams en mode `KEYS_ONLY`.
Le handler `promotion_handler.lambda_handler` publie les insertions de rapports
sur le bus par défaut avec la source `radio-mlops.comparison-test` et le type
`Simulation Comparison Recorded`. La règle EventBridge cible le même handler
pour traiter la référence du rapport. La décision est réservée dans DynamoDB
par exécution et technologie avant toute écriture dans le registre S3 isolé.

Un candidat qui franchit les seuils est versionné depuis son artefact
SageMaker avec vérification SHA-256. L'activation compare l'ETag du pointeur.
Le contrôle exécute `/health`, `/models/status` et `/predict` sur FastAPI
embarquée dans la Lambda. Si un contrôle échoue, le pointeur précédent est
restauré conditionnellement et l'API est vérifiée avec l'ancien modèle.

Les lignes `simulation-holdout-fixture#` utilisent des métriques simulées.
Le mode de test déclenche une réponse HTTP 503 pour vérifier le rollback NR.
Les lignes `simulation-promotion#` et `simulation-promotion-fixture#` conservent
leurs résultats indépendamment. Un résultat `FAILED` ou `PROCESSING` persistant
doit être examiné avant une reprise manuelle.

### Reprise de la vérification après activation

La promotion réserve une ligne par exécution et technologie pour 140 secondes.
Cette durée dépasse le timeout Lambda de 120 secondes. En cas de double
livraison pendant ce délai, le handler demande une nouvelle tentative. Lorsque
le délai expire, une autre invocation peut reprendre la réservation.

Le pointeur activé contient l'identifiant de l'opération et le pointeur
précédent. Si l'invocation s'interrompt après l'écriture du pointeur, le
rejeu reprend le contrôle FastAPI sur la version active. En cas d'échec,
la restauration conditionnelle utilise le pointeur précédent. Les états
terminaux restent idempotents. Avant d'appliquer un rollback, le handler consigne son intention dans DynamoDB.
Si S3 a déjà restauré le pointeur, le rejeu vérifie son empreinte et contrôle
l'ancien modèle avant d'enregistrer le résultat, sans réactiver le candidat.

Après une réponse SageMaker perdue, une réservation START_PENDING cherche
d'abord l'exécution existante à partir du jeton. Avant de réutiliser son ARN,
le handler vérifie la description, la version du pipeline et les paramètres.
Le rôle Lambda doit pouvoir lister les exécutions et leurs paramètres.
