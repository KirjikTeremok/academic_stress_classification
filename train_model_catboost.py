import pandas as pd
from catboost.utils import eval_metric
import mlflow
import pickle
from catboost import CatBoostClassifier


X_train = pd.read_csv('train.csv')
y_train = X_train.pop('Rate your academic stress index ')
X_test = pd.read_csv('test.csv')
y_test = X_test.pop('Rate your academic stress index ')

mlflow.set_experiment('academic_stress_catboost')


with mlflow.start_run():
    iterations = 300
    learning_rate = 0.6
    l2_leaf_reg = 0.1

    catboost_model = CatBoostClassifier(iterations=iterations, learning_rate=learning_rate, l2_leaf_reg=l2_leaf_reg)
    catboost_model.fit(X_train, y_train)
    catboost_model_prediction = catboost_model.predict(X_test)
    y_test_numpy = y_test.to_numpy()

    accuracy = eval_metric(y_test_numpy, catboost_model_prediction, 'Accuracy')
    precision = eval_metric(y_test_numpy, catboost_model_prediction, 'Precision')
    recall = eval_metric(y_test_numpy, catboost_model_prediction, 'Recall')

    mlflow.log_metric('accuracy', accuracy[0])
    mlflow.log_metric('precision', precision[0])
    mlflow.log_metric('recall', recall[0])

    mlflow.log_param('model_type', 'catboost')
    mlflow.log_param('l2_leaf_reg', l2_leaf_reg)
    mlflow.log_param('learning_rate', learning_rate)
    mlflow.log_param('iterations', iterations)



    mlflow.sklearn.log_model(catboost_model, 'model')
    mlflow.log_param('train_size', X_train.shape[0])
    mlflow.log_param('test_size', X_test.shape[0])

    with open('model_weights/catboost_model.pkl', 'wb') as f:
        pickle.dump(catboost_model, f)

    print(f'accuracy - {accuracy}, precision - {precision}, recall - {recall}')
