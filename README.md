# Setup
```
cd project-folder
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

# Execution
```
python3 src/agents/sample.py
```

### If training model:
```
python3 src/agents/ppo/train_ppo.py 
```

### If executing model:
```
python3 src/agents/ppo/eval_ppo.py
```



