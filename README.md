# AgenticRAG

**Assistant intelligent multi-sources pour la Data Science, le Machine Learning et l'intelligence artificielle.**

AgenticRAG est un projet académique de Retrieval-Augmented Generation (RAG) agentique. Il combine la recherche dans des documents techniques, l'interrogation d'une base de données relationnelle et la recherche Web afin de produire des réponses contextualisées, accompagnées de citations et vérifiées par l'agent.

L'application propose une interface conversationnelle Streamlit, une orchestration avec LangGraph et quatre modes d'exécution, dont une architecture multi-agent et une intégration locale du Model Context Protocol (MCP).

## Sommaire

- [Objectifs](#objectifs)
- [Fonctionnalités](#fonctionnalités)
- [Architecture](#architecture)
- [Sources de connaissances](#sources-de-connaissances)
- [Modes d'exécution](#modes-dexécution)
- [Technologies](#technologies)
- [Structure du projet](#structure-du-projet)
- [Installation et lancement](#installation-et-lancement)
- [Exemples d'utilisation](#exemples-dutilisation)
- [Sécurité et fiabilité](#sécurité-et-fiabilité)
- [Tests et évaluation](#tests-et-évaluation)
- [Limites et perspectives](#limites-et-perspectives)

## Objectifs

- Fournir un assistant spécialisé en Data Science, Machine Learning, Deep Learning, MLOps et IA générative.
- Sélectionner dynamiquement les sources nécessaires à une question.
- Combiner des informations non structurées (PDF, Web) et structurées (SQL).
- Améliorer la traçabilité des réponses par les citations, la réflexion et la trace d'exécution.
- Comparer le RAG classique au RAG agentique en matière de complétude, d'abstention, de latence et de consommation de tokens.
- Explorer l'utilisation de MCP et d'agents spécialisés sans supprimer le mode agentique initial.

## Fonctionnalités

| Fonctionnalité | Description |
| --- | --- |
| RAG documentaire | Recherche sémantique dans les PDF indexés dans ChromaDB. |
| Text-to-SQL | Conversion d'une question en requête SQLite en lecture seule. |
| Recherche Web | Recherche de références et d'informations externes avec Tavily. |
| Planification dynamique | Sélection des outils pertinents et formulation de leurs requêtes. |
| Évaluation du contexte | Contrôle de la suffisance des informations et reformulation si nécessaire. |
| Réflexion et citations | Vérification interne de la réponse et résolution des identifiants de citations. |
| Mémoire conversationnelle | Compréhension des questions de suivi, isolation des conversations et conservation des tours vérifiés. |
| Guardrails | Validation des entrées, contrôle du périmètre, filtrage des sources suspectes et protection SQL. |
| Multi-Agent | Délégation des tâches à des agents spécialisés par un superviseur. |
| MCP | Accès aux trois outils à travers un serveur MCP local. |
| Interface et traçabilité | Conversation, sources citées et récupérées, statistiques et étapes d'exécution. |
| Évaluation | Mesures de latence, appels LLM, tokens et comparaison avec le RAG classique. |

## Architecture

### Flux de traitement

Le schéma représente les principales étapes logiques. Les branches de refus, d'erreur et les contrôles intermédiaires sont simplifiés.

```mermaid
flowchart TD
    U["Utilisateur / Streamlit"] --> I["Validation de la question"]
    I --> C["Contextualisation et mémoire"]
    C --> G{"Périmètre autorisé ?"}
    G -- Non --> STOP["Refus ou erreur contrôlée"]
    G -- Oui --> P["Planification dynamique"]
    P --> R["Exécution des outils sélectionnés"]
    R --> D["PDF / ChromaDB"]
    R --> S["Text-to-SQL / SQLite"]
    R --> W["Web / Tavily"]
    D --> M["Fusion et filtrage des sources"]
    S --> M
    W --> M
    M --> E{"Contexte suffisant ?"}
    E -- Non --> Q{"Reformulation disponible ?"}
    Q -- Oui --> P2["Reformuler la requête"]
    P2 --> P
    Q -- Non --> STOP
    E -- Oui --> A["Génération de la réponse"]
    A --> V{"Réflexion et validation des citations"}
    V -- Vérifiée --> F["Réponse et sources citées"]
    V -- Non vérifiée --> H["Correction limitée ou abstention"]
    H -. Nouvelle vérification si autorisée .-> V
    H --> STOP
    F --> MEM["Mémoire : tour vérifié si conversation active"]
```

### Architecture multi-agent et MCP

Le Supervisor réutilise le planner existant. Les agents spécialisés exécutent des tâches de récupération ciblées ; la vérification finale reste dans le graphe principal. Il ne s'agit pas de trois conversations LLM autonomes : chaque spécialiste conserve un rôle et un outil définis.

```mermaid
flowchart TD
    UI["AgentGraph / LangGraph"] --> SUP["Supervisor Agent"]
    SUP --> DA["Document Agent"]
    SUP --> SA["SQL Agent"]
    SUP --> WA["Web Agent"]
    DA --> D["document_retrieval"]
    SA --> S["sql_retrieval"]
    WA --> W["web_search"]
    D --> T{"Transport"}
    S --> T
    W --> T
    T -- Direct --> L["Outils locaux AgentTools"]
    T -- MCP --> MC["MCPToolClient"]
    MC --> MS["Serveur FastMCP local"]
    MS --> L
    L --> KB["ChromaDB / SQLite / Tavily"]
    KB --> MERGE["Retour des sources / graphe principal"]
```

| Agent | Responsabilité |
| --- | --- |
| Supervisor Agent | Planifier, contrôler les outils autorisés et déléguer les tâches. |
| Document Agent | Rechercher des passages pertinents dans les documents techniques. |
| SQL Agent | Récupérer les données structurées en préservant les filtres et métriques demandés. |
| Web Agent | Rechercher des informations et références en ligne. |

Les spécialistes peuvent utiliser les mêmes outils directement ou via MCP selon le mode choisi. Les tentatives de récupération et de reformulation sont limitées. MCP est une couche d'accès aux outils ; il ne remplace ni LangGraph ni le Supervisor.

## Sources de connaissances

### 1. Documents PDF

Corpus technique utilisé lors des tests :

| Paramètre | Valeur |
| --- | --- |
| Documents | 9 PDF |
| Pages du corpus | 178 |
| Chunks indexés | 460 |
| Modèle d'embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Dimension | 384 |
| Base vectorielle | ChromaDB |
| Collection | `dataassist_knowledge` (configuration initiale) |
| Top-K documentaire | 4 |

Les documents couvrent notamment la préparation des données, le Machine Learning, l'évaluation des modèles, PyTorch, le Deep Learning, le MLOps et l'IA générative. Les passages récupérés conservent leurs métadonnées de source et de page.

### 2. Base SQLite

La base de démonstration `agentic_rag.db` contient :

| Table | Nombre d'enregistrements | Rôle |
| --- | ---: | --- |
| `datasets` | 4 | Jeux de données |
| `models` | 4 | Modèles de Machine Learning |
| `experiments` | 16 | Résultats expérimentaux de démonstration |

```mermaid
erDiagram
    datasets ||--o{ experiments : dataset_id
    models ||--o{ experiments : model_id
    datasets {
        integer dataset_id PK
        text name
        text domain
        integer num_samples
    }
    models {
        integer model_id PK
        text name
        text family
    }
    experiments {
        integer experiment_id PK
        integer dataset_id FK
        integer model_id FK
        real accuracy
        real f1_score
        real training_time_seconds
        text data_origin
    }
```

**Important :** les 16 expériences initiales sont simulées. La colonne `data_origin` permet de distinguer les résultats simulés des résultats mesurés. Les valeurs de performance ne sont pas des résultats d'entraînements réels.

### 3. Recherche Web

Tavily complète les sources internes lorsque la question nécessite une information externe ou récente. La configuration testée retourne jusqu'à trois résultats par recherche Web.

## Modes d'exécution

Le sélecteur **Execution mode** de Streamlit permet de changer de mode. Un changement démarre une nouvelle conversation.

| Mode | Orchestration | Accès aux outils | Serveur MCP nécessaire |
| --- | --- | --- | --- |
| Agentic RAG | Agent principal | Direct | Non |
| Agentic RAG + MCP | Agent principal | MCP | Oui |
| Multi-Agent | Supervisor + spécialistes | Direct | Non |
| Multi-Agent + MCP | Supervisor + spécialistes | MCP | Oui |

Le RAG classique, sans planification dynamique ni réflexion agentique, est conservé dans `RAGService` comme référence pour l'évaluation. Il ne correspond pas à un cinquième mode du sélecteur Streamlit.

## Technologies

| Technologie | Utilisation |
| --- | --- |
| Python 3.12 | Langage principal (environnement testé : 3.12.10) |
| LangChain | Intégration du LLM, outils et chaînes |
| LangGraph | Orchestration et état de l'agent |
| Google Gemini | Planification, génération, Text-to-SQL et vérification |
| Hugging Face / Sentence Transformers | Embeddings documentaires |
| ChromaDB | Stockage et recherche vectoriels |
| SQLite | Données structurées de démonstration |
| Tavily | Recherche Web |
| MCP / FastMCP | Exposition et invocation des outils |
| Streamlit | Interface utilisateur |
| pandas | Traitement des données et résultats d'évaluation |

Modèle de génération utilisé pendant l'évaluation : `gemini-3.5-flash-lite`. Versions MCP installées lors des tests : `mcp==1.30.0` et `langchain-mcp-adapters==0.3.2`. Le client opérationnel utilise le SDK MCP natif.

## Structure du projet

Arborescence fonctionnelle, limitée aux principaux fichiers et dossiers identifiés :

```text
AgenticRag/
├── app.py                       # Interface Streamlit
├── requirements.txt             # Dépendances Python
├── README.md
├── .env                         # Configuration locale (non versionnée)
├── assets/                      # Styles de l'interface
├── docs/                        # Documentation du projet
├── chroma_db/                   # Index vectoriel persistant
├── data/
│   └── evaluation/
│       └── agentic_comparison/
│           ├── evaluation_questions.csv
│           └── benchmark_results.csv
├── src/
│   ├── config.py                # Paramètres et chemins
│   ├── api_clients.py           # Gemini, Tavily, gestion des erreurs
│   ├── rag_service.py           # RAG classique et retriever
│   ├── sql_service.py           # Exécution SQL sécurisée
│   ├── text_to_sql.py           # Génération des requêtes SQL
│   ├── tools.py                 # Outils de récupération
│   ├── agent_state.py           # État LangGraph
│   ├── agent_planner.py         # Sélection dynamique des outils
│   ├── agent_nodes.py           # Nœuds et exécution des outils
│   ├── agent_graph.py           # Graphe agentique
│   ├── guardrails.py            # Contrôles de sécurité
│   ├── conversation_memory.py   # Mémoire conversationnelle
│   ├── citation_manager.py       # Gestion des citations
│   ├── specialized_agents.py    # Agents spécialisés
│   ├── supervisor_agent.py      # Supervision et délégation
│   ├── mcp_server.py            # Serveur MCP local
│   ├── mcp_client.py            # Client MCP
│   ├── evaluation_metrics.py    # Télémétrie LLM
│   ├── run_benchmark.py         # Comparaison RAG / Agentic RAG
│   └── ui_components.py         # Composants de l'interface
└── tests/                      # Tests unitaires et d'intégration
```

L'emplacement exact de la base SQLite, des PDF bruts et des scripts d'initialisation dépend de la configuration du dépôt. Les chemins de `src/config.py` font référence.

## Installation et lancement

### 1. Prérequis

- Python 3.12 et pip.
- Un accès Internet pour Gemini, Tavily et, au premier chargement, le téléchargement du modèle d'embeddings.
- Une clé API Google Gemini et une clé API Tavily.
- Les fichiers du projet, le corpus autorisé et les bases locales initialisées.

Depuis la racine d'une copie du projet (le dépôt GitHub sera publié séparément), ouvrir PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Si MCP a été ajouté après l'installation des dépendances et n'est pas encore inclus dans `requirements.txt` :

```powershell
python -m pip install mcp==1.30.0 langchain-mcp-adapters==0.3.2
python -m pip check
```

Sur Linux/macOS, l'activation de l'environnement est `source .venv/bin/activate`. Le projet a été validé sous Windows ; les autres environnements n'ont pas été testés ici.

### 2. Variables d'environnement

Créer un fichier local `.env` à la racine et y renseigner ses propres identifiants :

```dotenv
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Un token Hugging Face peut être configuré localement via `HF_TOKEN` si nécessaire ; l'accès public au modèle d'embeddings a fonctionné sans authentification.

Ne jamais publier le fichier `.env`, des clés API ou des jetons. Un modèle `.env.example` sans valeurs secrètes doit accompagner le dépôt public.

Les paramètres du modèle, les chemins des données, les valeurs Top-K, les délais et les limites de reformulation sont centralisés dans `src/config.py`.

### 3. Préparer les bases locales

Pour reproduire exactement le corpus, conserver les neuf PDF autorisés et reconstruire l'index avec les mêmes paramètres d'embeddings et de découpage. La configuration initiale utilisait des chunks de 800 caractères avec un chevauchement de 100 caractères.

La base SQLite doit être initialisée avec le schéma et les données de démonstration fournis par le projet. Les données et scripts de préparation doivent être distribués ou documentés avec le dépôt afin de permettre une installation à partir de zéro.

**Vérifier les bases existantes** depuis l'environnement virtuel :

```powershell
python -c "from src.rag_service import RAGService; print(RAGService().get_statistics())"
python -m tests.test_database
python -m tests.test_sql_service
```

Sur le corpus original, la première commande affiche 9 documents et 460 chunks ; les tests SQL retrouvent 16 expériences et confirment les restrictions de lecture seule.

> Pour une première installation sans index ni base SQLite, exécuter les scripts d'indexation et d'initialisation du projet avant ces vérifications. Les noms et commandes de ces scripts restent à confirmer à partir de l'arborescence locale avant publication de ce README.

### 4. Lancer l'application

```powershell
python -m streamlit run app.py
```

Ouvrir `http://localhost:8501` (ou l'adresse affichée par Streamlit).

Choisir **Agentic RAG** ou **Multi-Agent** pour un fonctionnement direct.

### 5. Lancer MCP (optionnel)

Pour les modes utilisant MCP, ouvrir deux terminaux dans le projet, avec le même environnement virtuel.

**Terminal 1 — Serveur MCP HTTP :**

```powershell
python -m src.mcp_server --http
```

Le transport retenu après les tests sous Windows est Streamable HTTP, sur l'endpoint local `http://127.0.0.1:8765/mcp`. Laisser le serveur en cours d'exécution.

**Terminal 2 — Application Streamlit :**

```powershell
python -m streamlit run app.py
```

Sélectionner **Agentic RAG + MCP** ou **Multi-Agent + MCP** dans l'interface.

Test indépendant du client MCP :

```powershell
python -c "from src.mcp_client import MCPToolClient; c = MCPToolClient(); print('Results:', len(c.invoke('document_retrieval', 'What is Random Forest?')))"
```

Avec le corpus original, le résultat observé est de quatre passages documentaires.

> Ce serveur est destiné à une démonstration locale. Ne pas exposer le serveur sans protection sur Internet.

### 6. Exécution du graphe en ligne de commande

Mode direct par défaut, en désactivant explicitement les options dans PowerShell :

```powershell
$env:AGENTICRAG_USE_MCP = "0"
$env:AGENTICRAG_MULTI_AGENT = "0"
python -c "from src.agent_graph import AgentGraph; r = AgentGraph().run('What is Random Forest?'); print(r['answer']); print(r['trace'])"
```

Multi-Agent avec MCP (serveur déjà démarré) :

```powershell
$env:AGENTICRAG_USE_MCP = "1"
$env:AGENTICRAG_MULTI_AGENT = "1"
python -c "from src.agent_graph import AgentGraph; r = AgentGraph().run('Explain F1-score and report the average F1-score of Random Forest in our simulated experiment database using local PDFs and an additional web reference.'); print(r['answer']); print(r['trace'])"
```

Pour le mode Multi-Agent direct, utiliser `AGENTICRAG_MULTI_AGENT=1` et `AGENTICRAG_USE_MCP=0` ; pour l'agent principal avec MCP, l'inverse. Dans Streamlit, les options sont gérées par le sélecteur de mode.

## Exemples d'utilisation

| Question d'exemple | Sources attendues |
| --- | --- |
| What is Random Forest? | PDF |
| How many experiments are stored in our database? | SQL |
| Find recent research on retrieval-augmented generation. | Web |
| Using local PDF documents, explain F1-score and report the average F1-score of Random Forest in our simulated experiment database. | PDF + SQL |
| Using local PDF documents, explain how PyTorch autograd works, and find an online reference. | PDF + Web |
| How many experiments are stored in our database? Also use web search to explain experimental reproducibility in machine learning. | SQL + Web |
| Using local PDF documents, define F1-score, calculate the average F1-score of Random Forest in our simulated experiment database, and provide an additional web reference. | PDF + SQL + Web |

### Exemple de réponse multi-sources

Sur la question combinant PDF, SQL et Web, une exécution réelle avec Multi-Agent + MCP a fourni :

- une définition documentée du F1-score ;
- un résultat SQL de **0,9175** pour le F1-score moyen de Random Forest dans la base simulée ;
- une référence Web complémentaire ;
- des citations résolues vers les sources documentaires, SQL et Web.

Le nombre de sources et la formulation de la réponse peuvent varier d'une exécution à l'autre.

### Mémoire conversationnelle

Dans la même conversation, poser :

```text
Which model has the highest average F1-score in our simulated experiment database?
What is its average F1-score?
```

La seconde question est contextualisée en utilisant la réponse vérifiée précédente. Avec les données initiales, Random Forest possède le meilleur F1-score moyen, soit 0,9175. L'interface affiche le contexte conversationnel lorsque la mémoire est utilisée.

### Interface

Les trois onglets de réponse permettent de consulter :

- **Cited Sources** : sources effectivement citées, avec les identifiants d'origine ;
- **Retrieved Sources** : sources récupérées disponibles ;
- **Agent Details** : outils, statistiques et trace d'exécution.

Le mode de démonstration combiné a généré une réponse vérifiée avec des sources PDF, SQL et Web. Les traces de terminal confirment également la délégation aux spécialistes et l'invocation MCP.

## Sécurité et fiabilité

| Mécanisme | Objectif |
| --- | --- |
| Validation des entrées | Rejeter les questions invalides et certaines tentatives de prompt injection. |
| Classification du périmètre | Refuser les demandes hors sujet ou interdites avant récupération. |
| Filtrage des sources | Écarter les sources suspectes avant l'utilisation de leur contenu. |
| SQL en lecture seule | Bloquer les écritures, les accès interdits et les requêtes multiples testées. |
| Restriction des outils | Empêcher le planner et les agents d'utiliser des outils non autorisés. |
| Citations | Vérifier le format des références et leur correspondance avec les sources récupérées. |
| Réflexion | Vérifier la réponse par rapport au contexte et s'abstenir si nécessaire. |
| Gestion des erreurs | Traiter les timeouts, limites API, erreurs de connexion et échecs partiels. |
| Mémoire contrôlée | Isoler les conversations et ne conserver que les tours vérifiés. |

Les résultats des tests démontrent la prise en charge des scénarios couverts ; ils ne garantissent pas l'absence de toute injection ou vulnérabilité. Une réponse marquée « vérifiée » est vérifiée par les mécanismes internes, pas certifiée par un expert externe.

## Tests et évaluation

### Tests hors quota ou avec appels simulés

Depuis la racine :

```powershell
python -m tests.test_sql_service
python -m tests.test_input_guardrails
python -m tests.test_prompt_injection
python -m tests.test_source_guardrails
python -m tests.test_agent_security
python -m tests.test_api_failures
python -m tests.test_citation_manager
python -m tests.test_execution_trace
python -m tests.test_conversation_memory
python -m tests.test_planner_retry
python -m tests.test_allowed_tools
python -m tests.test_evaluation_metrics
python -m tests.test_specialized_agents
python -m tests.test_supervisor_agent
python -m tests.test_agent_nodes_mcp
python -m tests.test_multi_agent_integration
```

Les scénarios correspondants ont réussi lors des validations communiquées. Les tests SQLite nécessitent la base de démonstration. Les tests d'intégration avec mocks évitent principalement les appels aux services externes.

### Tests fonctionnels avec services réels

```powershell
python -m tests.test_langchain_tools
python -m tests.test_dynamic_sources
python -m tests.test_conversational_agent
python -m tests.test_performance_measurement
```

Ces tests peuvent consommer les quotas Gemini et Tavily. Les combinaisons multi-sources ont été validées par des exécutions réelles, même si certains essais du test dynamique initial nécessitaient une nouvelle tentative.

Pour vérifier MCP et l'intégration multi-agent, démarrer d'abord le serveur HTTP pour les appels réels :

```powershell
python -m tests.test_mcp_server
python -m tests.test_agent_nodes_mcp --live
python -m tests.test_multi_agent_integration --live
```

Le premier test vérifie notamment la découverte des trois outils et le rejet d'une entrée vide. Les deux tests `--live` récupèrent réellement des passages documentaires.

### Protocole de benchmark

Deux expériences ont été définies :

- **A :** 10 questions documentaires, avec restriction de l'Agentic RAG au seul outil PDF pour une comparaison plus équitable avec le RAG classique.
- **B :** 7 questions nécessitant des sources multiples, pour évaluer la capacité d'orchestration.

Le plan prévoyait 34 exécutions (17 questions × 2 systèmes). Les mesures incluent la latence d'exécution hors initialisation, les appels LLM et les tokens rapportés par le fournisseur. Le statut de réussite logiciel est distingué de la qualité de la réponse.

Exemples de lancement par petits lots :

```powershell
$env:AGENTICRAG_USE_MCP = "0"
$env:AGENTICRAG_MULTI_AGENT = "0"
python -m src.run_benchmark --experiment A --limit 4
python -m src.run_benchmark --experiment B --limit 4
```

Le benchmark conserve ses résultats dans :

```text
data/evaluation/agentic_comparison/benchmark_results.csv
```

En cas de limite API, le benchmark se met en pause ; relancer après disponibilité du service. Ne pas supprimer les échecs techniques ni remplacer des abstentions achevées pour améliorer artificiellement les résultats.

### Résultats quantitatifs disponibles

Analyse exploratoire du 28 décembre 2026 — expérience A, six questions appariées, même modèle et même Top-K initial.

| Indicateur | RAG classique | Agentic RAG |
| --- | ---: | ---: |
| Questions appariées | 6 | 6 |
| Succès déclaré par le logiciel | 6/6 | 4/6 |
| Réponses exploitables (lecture manuelle) | 5/6 | 4/6 |
| Réponses complètes (lecture manuelle) | 3/6 | 4/6 |
| Vérification interne positive | Non applicable | 4/6 |
| Latence moyenne | 1,71 s | 6,70 s |
| Appels LLM moyens | 1,00 | 5,33 |
| Tokens totaux moyens | 1 016 | 4 841 |

L'Agentic RAG a réalisé davantage de réponses complètes dans ce petit échantillon, mais s'est aussi abstenu plus souvent. Sa latence moyenne est environ 3,9 fois supérieure et sa consommation moyenne de tokens environ 4,8 fois supérieure. Ce surcoût correspond notamment aux étapes de planification, de contrôle du contexte et de vérification.

Les trois tentatives techniques interrompues par `API_RATE_LIMIT` sont exclues des agrégats ; les abstentions achevées sont incluses. Le CSV contient 17 lignes au total : 14 exécutions achevées, dont 12 appariées, et 3 tentatives interrompues. La lecture manuelle est descriptive et ne constitue pas une évaluation indépendante ou une preuve statistique de supériorité.

### Validation multi-sources et des modes

L'expérience B n'a pas pu être achevée quantitativement en raison des limites API. Les quatre combinaisons PDF + SQL, PDF + Web, SQL + Web et PDF + SQL + Web ont néanmoins été validées par des tests fonctionnels réels.

| Mode Streamlit | Validation fonctionnelle |
| --- | --- |
| Agentic RAG | Réponse documentaire avec citations |
| Agentic RAG + MCP | Réponse documentaire, récupération MCP testée séparément |
| Multi-Agent | Réponse PDF + SQL vérifiée lors d'un nouvel essai après une abstention |
| Multi-Agent + MCP | Réponse PDF + SQL + Web vérifiée ; délégation et appels MCP observés dans une exécution terminal |

Les mesures quantitatives de l'expérience A concernent le RAG classique et le mode agentique direct documentaire ; elles ne mesurent pas le coût supplémentaire de MCP ou du Multi-Agent.

## Limites et perspectives

- Dépendance à la disponibilité et aux quotas des services Gemini et Tavily.
- Taille limitée du corpus documentaire et du benchmark.
- Données SQLite simulées, non représentatives de performances réelles.
- Possibilité d'abstention lorsque le contexte est jugé insuffisant.
- Latence et consommation de tokens plus élevées pour le traitement agentique.
- Vérification interne dépendante du modèle, sans garantie absolue de fidélité.
- Serveur MCP local ; exposition publique, authentification et déploiement de production à prévoir.
- Évaluation quantitative à étendre aux sources mixtes, aux quatre modes et à un jeu de questions plus large.

Parmi les améliorations possibles : enrichissement du corpus, amélioration de la recherche (hybride ou reranking), réduction du nombre d'appels LLM, suivi des métriques sur plusieurs répétitions, conteneurisation et contrôle d'accès au serveur MCP.

## Dépannage

| Problème | Action |
| --- | --- |
| `API_RATE_LIMIT` | Attendre le renouvellement du quota et reprendre les tests par petits lots. |
| Erreur d'authentification | Vérifier les clés dans le fichier local `.env`, sans les afficher. |
| Base ChromaDB absente ou vide | Vérifier le chemin, la collection et l'indexation du corpus. |
| Timeout MCP | Vérifier que le serveur HTTP local est lancé et que son endpoint correspond à celui du client. |
| Avertissement Hugging Face sans authentification | L'accès au modèle public peut fonctionner ; configurer éventuellement `HF_TOKEN`. |
| Contexte insuffisant | Vérifier les sources, le périmètre et la trace de récupération ; reformuler la question si nécessaire. |

## Auteur

**Mariem JOUILI**  
Étudiante ingénieure en Data Science — École Polytechnique de Sousse.

Projet académique · Année 2026–2027.

## Droits d'utilisation

Avant toute distribution publique, vérifier les droits de redistribution des PDF et des éventuelles données externes. Exclure les secrets et les résultats contenant des informations sensibles. Aucune licence open source n'est affirmée ici tant qu'un fichier de licence n'a pas été choisi et ajouté au dépôt.
