"""Train-only preprocessing cho24 original variables, không supervised encoding."""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler,FunctionTransformer
from sklearn.impute import SimpleImputer


class MatrixAudit(TransformerMixin,BaseEstimator):
    def fit(self,X,y=None):
        self.shape_=list(X.shape);self.sparse_=sparse.issparse(X);self.dtype_=str(X.dtype)
        self.nbytes_=int(X.data.nbytes+X.indices.nbytes+X.indptr.nbytes) if self.sparse_ else int(X.nbytes)
        return self
    def transform(self,X):return X


def dense_float32(X):
    # XGBoost dùng dense để original numeric zero không trở thành implicit missing.
    return X.astype(np.float32).toarray() if sparse.issparse(X) else np.asarray(X,dtype=np.float32)


def preprocessor(model,schema):
    numeric=[]
    if schema['numeric_missing']:numeric.append(('imputer',SimpleImputer(strategy='median')))
    if model=='logreg':numeric.append(('scaler',StandardScaler()))
    numerical=Pipeline(numeric) if numeric else 'passthrough'
    category=[]
    if schema['categorical_missing']:category.append(('imputer',SimpleImputer(strategy='most_frequent')))
    category.append(('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=True,dtype=np.float64)))
    boolean=SimpleImputer(strategy='most_frequent') if schema['boolean_missing'] else 'passthrough'
    columns=ColumnTransformer([('numeric',numerical,schema['numeric']),('categorical',Pipeline(category),schema['categorical']),
        ('boolean',boolean,schema['boolean'])],sparse_threshold=1.0,remainder='drop',n_jobs=1)
    steps=[('columns',columns)]
    if model=='xgboost':steps.append(('dense',FunctionTransformer(dense_float32,accept_sparse=True,validate=False)))
    steps.append(('matrix_audit',MatrixAudit()))
    return Pipeline(steps)


def preprocessing_metadata(fitted):
    columns=fitted.named_steps['columns'];audit=fitted.named_steps['matrix_audit']
    result=dict(encoded_feature_names=columns.get_feature_names_out().tolist(),encoded_columns=audit.shape_[1],
        training_rows=audit.shape_[0],training_matrix_bytes=audit.nbytes_,matrix_sparse=audit.sparse_,matrix_dtype=audit.dtype_,
        categories=[values.tolist() for values in columns.named_transformers_['categorical'].named_steps['onehot'].categories_])
    numeric=columns.named_transformers_['numeric']
    if hasattr(numeric,'named_steps') and 'scaler' in numeric.named_steps:
        result['scaler_mean']=numeric.named_steps['scaler'].mean_.tolist()
        result['scaler_scale']=numeric.named_steps['scaler'].scale_.tolist()
    if hasattr(numeric,'named_steps') and 'imputer' in numeric.named_steps:
        result['numeric_imputer_statistics']=numeric.named_steps['imputer'].statistics_.tolist()
    return result
