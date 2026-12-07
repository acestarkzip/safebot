# SafeBot

**AI-assisted robot workplace risk analysis**

SafeBot is an educational prototype that combines machine learning and AI-generated explanations to explore risk assessment in shared human-robot workspaces.

## Features

| Feature | Description |
| --- | --- |
| Environment input | Robot speed, worker distance, obstacles, congestion, emergency stop status |
| Risk classification | Random Forest predicts Low, Medium, or High |
| AI analysis | OpenAI API generates explanations and improvement suggestions |
| Dashboard | Streamlit risk statistics and visualization |
| History | SQLite storage and retrieval |
| Export | CSV and PDF reports |

## Machine learning

- Model: Random Forest classifier
- Dataset: 1,000 synthetic workplace records with rule-generated labels
- Split: 80% training, 20% testing
- Evaluation: accuracy and classification report

The dataset is synthetic, not collected from real robot sensors. Model evaluation therefore does not establish real-world safety performance.

## Technology stack

Python, scikit-learn, pandas, NumPy, OpenAI API, Streamlit, SQLite, ReportLab, joblib.

## Repository structure

```text
safebot/
├── data/safety_data.csv
├── models/risk_model.pkl
├── app.py
├── agent.py
├── generate_data.py
├── train_model.py
├── requirements.txt
└── .env.example
```

## Getting started

```bash
git clone https://github.com/acestarkzip/safebot.git
cd safebot
pip install -r requirements.txt
```

Create a local `.env` file using `.env.example` as a reference:

```env
OPENAI_API_KEY=your_api_key_here
```

Keep credentials out of version control.

```bash
python generate_data.py
python train_model.py
streamlit run app.py
```

## Roadmap

- Isaac Sim integration
- ROS 2 robot telemetry
- Vision-based worker and obstacle detection
- Evaluation using real-world data
- Real-time workplace monitoring

## Safety notice

SafeBot is for education and experimentation only. It is not a certified safety system and does not replace professional risk assessments, industrial safety controls, or applicable safety standards.

[SSS Robotics](https://www.sssrobotics.com/) · [Author](https://github.com/acestarkzip)
