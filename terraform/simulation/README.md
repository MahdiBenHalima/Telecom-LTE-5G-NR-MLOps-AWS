# Déployer la simulation et l'API de préproduction

Cette configuration crée une nouvelle pile dans `us-east-1`. Utiliser un
nom de bucket unique et un environnement neuf. Les ressources créées
manuellement restent gérées séparément. Le pipeline SageMaker déjà publié
doit s'appeler `RadioLTEAndNRSimulationPipeline`, disposer de la version
indiquée et pouvoir lire les fichiers du nouveau bucket de simulation.

## Préparer les entrées

Depuis la racine du dépôt, avec Terraform et Python 3.12 :

```powershell
python terraform/simulation/build_bundle.py build/simulation/lambda.zip
Copy-Item terraform/simulation/simulation.tfvars.example terraform/simulation/simulation.tfvars
terraform -chdir=terraform/simulation init
terraform -chdir=terraform/simulation validate
terraform -chdir=terraform/simulation plan -var-file=simulation.tfvars
```

Renseigner le fichier de variables avant le plan. Fournir l'archive
`Dataset_01.zip` de Zenodo et les deux archives v1 de référence.
Terraform vérifie le MD5 publié de Zenodo et les SHA-256 des modèles.
Les chemins relatifs des variables sont évalués depuis `terraform/simulation`.

La configuration attend quatre rôles d'exécution Lambda distincts créés par
un administrateur, avec la confiance `lambda.amazonaws.com`. Chaque rôle
a besoin de `logs:CreateLogStream` et `logs:PutLogEvents` sur son groupe.
Délimiter les autres permissions aux ressources de la pile :

| Rôle | Accès requis |
|---|---|
| Lancement | Lire les manifestes et CSV entrants. Écrire et contrôler les snapshots du préfixe `datasets/validated-simulation/`. Lire et écrire les réservations DynamoDB. Lancer le pipeline de simulation et lister ou décrire ses exécutions et paramètres. |
| Comparaison | Lire le jeu Zenodo, les snapshots, les modèles de référence et les artefacts de l'exécution. Lire et écrire les rapports dans la table de simulation. Lister les étapes et décrire les jobs et exécutions autorisés. |
| Promotion | Lire et traiter le flux DynamoDB, consigner la décision dans la table et publier `events:PutEvents` sur le bus par défaut. Lire les artefacts SageMaker et écrire les modèles et pointeurs du registre de simulation. |
| API | Lire les fichiers sous `model-registry/` dans le bucket de simulation. |

Les rôles de comparaison et de promotion doivent aussi pouvoir lire les artefacts
du préfixe de sorties SageMaker. Le rôle SageMaker doit avoir accès aux entrées
de la pile. Pour figer les entrées, protéger le préfixe de snapshots contre
les écrasements et suppressions pendant les exécutions. Le principal qui
applique Terraform doit disposer notamment de `iam:PassRole` pour ces rôles.
L'invocateur de l'URL FastAPI doit disposer de `lambda:InvokeFunctionUrl` et
de `lambda:InvokeFunction` pour la fonction, avec un appel signé SigV4.

## Exécuter

Après revue du plan et autorisation des ressources, appliquer la pile :

```powershell
terraform -chdir=terraform/simulation apply -var-file=simulation.tfvars
terraform -chdir=terraform/simulation output
```

L'API est accessible via une Function URL configurée avec `AWS_IAM`.
Contrôler `/health`, `/models/status` et `/predict`. Les bases SQLite de
cette API de test se trouvent dans `/tmp` de la Lambda.

La règle de lancement reste désactivée tant que `enable_training` vaut
`false`. Pour une simulation approuvée, l'activer, déposer les deux CSV sous
`datasets/incoming/<batch_id>/`, puis publier le manifeste dans ce même
préfixe. Vérifier les entrées `simulation-launch#`, `simulation-holdout#`
et `simulation-promotion#` dans DynamoDB. Le résultat validé pour les
challengers actuels est la conservation des deux champions.

## Références des artefacts de départ

- [Zenodo Dataset_01](https://doi.org/10.5281/zenodo.17815388)
- Les modèles LTE et NR v1 proviennent de l'exécution auditée `example-champion-execution`.
  Le fichier de variables contient les empreintes attendues.
