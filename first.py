import pandas as pd
import numpy as np  
from zlib import crc32

housing = pd.read_csv("GDP_vs_Satisfaction.csv")
print(housing.head())               



def is_id_in_test_set(identifier, test_ratio):
    return crc32(np.int64(identifier)) < test_ratio * 2**32

def split_data_with_id_hash(data, test_ratio, id_column):
    ids = data[id_column]
    in_test_set = ids.apply(lambda id_: is_id_in_test_set(id_,test_ratio)) #id_ is representing each ID value duing iteration
    return data.loc[~in_test_set], data.loc[in_test_set]

housing_with_id = housing.reset_index()
train_set, test_set = split_data_with_id_hash(housing_with_id, 0.3, "index")

 
print(len(train_set))
print(len(test_set))

 