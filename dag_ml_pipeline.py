from airflow import DAG
from airflow.operators.bash import BashOperator
from datetime import datetime


dag = DAG(
    'ml_pipeline',
    start_date=datetime(2025,1,1),
    schedule_interval=None # None - выполение один раз, при запуске
    )

pull_task = BashOperator(task_id='pull_dvc', bash_command='dvc pull', dag=dag)
pull_task = BashOperator(task_id='load_data', bash_command='python dataloader.py', dag=dag)
