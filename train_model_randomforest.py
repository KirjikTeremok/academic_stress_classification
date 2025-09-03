import pandas as pd
from catboost.utils import eval_metric
import mlflow
import pickle
from sklearn.ensemble import RandomForestClassifier


X_train = pd.read_csv('train.csv')
y_train = X_train.pop('Rate your academic stress index ')
X_test = pd.read_csv('test.csv')
y_test = X_test.pop('Rate your academic stress index ')

mlflow.set_experiment('academic_stress_randomforest')


with mlflow.start_run():
    max_depth = 900
    min_samples_leaf = 1
    min_samples_split = 4

    randomforest_model = RandomForestClassifier(min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf, max_depth=max_depth)
    randomforest_model.fit(X_train, y_train)
    randomforest_model_prediction = randomforest_model.predict(X_test)
    y_test_numpy = y_test.to_numpy()

    accuracy = eval_metric(y_test_numpy, randomforest_model_prediction, 'Accuracy')
    precision = eval_metric(y_test_numpy, randomforest_model_prediction, 'Precision')
    recall = eval_metric(y_test_numpy, randomforest_model_prediction, 'Recall')

    mlflow.log_metric('accuracy', accuracy[0])
    mlflow.log_metric('precision', precision[0])
    mlflow.log_metric('recall', recall[0])

    mlflow.log_param('model_type', 'randomforest')
    mlflow.log_param('min_samples_split', min_samples_split)
    mlflow.log_param('min_samples_leaf', min_samples_leaf)
    mlflow.log_param('max_depth', max_depth)

    mlflow.sklearn.log_model(randomforest_model, 'model')
    mlflow.log_param('train_size', X_train.shape[0])
    mlflow.log_param('test_size', X_test.shape[0])

    with open('model_weights/randomforest_model.pkl', 'wb') as f:
        pickle.dump(randomforest_model, f)

    print(f'accuracy - {accuracy}, precision - {precision}, recall - {recall}')
