import pandas as pd
from sklearn.linear_model import LogisticRegression
from catboost.utils import eval_metric
import mlflow
import pickle


X_train = pd.read_csv('train.csv')
y_train = X_train.pop('Rate your academic stress index ')
X_test = pd.read_csv('test.csv')
y_test = X_test.pop('Rate your academic stress index ')

mlflow.set_experiment('academic_stress_logregress')


with mlflow.start_run():
    l1_ratio = 0.25

    logistic_model = LogisticRegression(l1_ratio=l1_ratio)
    logistic_model.fit(X_train, y_train)
    logistic_model_prediction = logistic_model.predict(X_test)
    y_test_numpy = y_test.to_numpy()

    accuracy = eval_metric(y_test_numpy, logistic_model_prediction, 'Accuracy')
    precision = eval_metric(y_test_numpy, logistic_model_prediction, 'Precision')
    recall = eval_metric(y_test_numpy, logistic_model_prediction, 'Recall')

    mlflow.log_metric('accuracy', accuracy[0])
    mlflow.log_metric('precision', precision[0])
    mlflow.log_metric('recall', recall[0])

    mlflow.log_param('model_type', 'logistic_regression')
    mlflow.log_param('l1', l1_ratio)


    mlflow.sklearn.log_model(logistic_model, 'model')
    mlflow.log_param('train_size', X_train.shape[0])
    mlflow.log_param('test_size', X_test.shape[0])

    with open('model_weights/logistic_model.pkl', 'wb') as f:
        pickle.dump(logistic_model, f)

    print(f'accuracy - {accuracy}, precision - {precision}, recall - {recall}')