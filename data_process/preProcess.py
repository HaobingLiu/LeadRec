import csv
import pandas as pd


def preprocess_and_filter(mashup_path, api_path, minApiNum):

    mashup_df = preprocess_Mmshup_csv(mashup_path)
    api_df = preprocess_api_csv(api_path)


    print("Filtering data...")


    mashup_df['api_count'] = mashup_df['memberapis'].apply(len)
    mashup_df = mashup_df[mashup_df['api_count'] >= minApiNum].copy()

    used_apis = set()
    mashup_df['memberapis'].apply(lambda apis: used_apis.update(apis))
    api_df = api_df[api_df['apiname'].isin(used_apis)].copy()


    mashup_df.reset_index(drop=True, inplace=True)
    api_df.reset_index(drop=True, inplace=True)

    mashup_df['index'] = range(len(mashup_df))

    api_df['index'] = range(len(mashup_df), len(mashup_df) + len(api_df))

    return mashup_df, api_df

def preprocess_Mmshup_csv(mashup_path):
    print("Processing raw mashup data...")
    processed_mashup_data = []
    with open(mashup_path, mode='r', encoding='utf-8') as csv_file:

        csv_reader = csv.DictReader(csv_file)


        for row in csv_reader:

            converted_row = {
                'mashupname': row['MashupName'].strip().lower(),
                'memberapis': row['MemberAPIs'].strip().lower().split(' @@@ '),
                'desc': row['desc'].strip(),
                'primary_category': row['primary_category'].strip().lower(),
                'all_category': " ".join(row['all_category'].strip().lower().split(', '))
            }

            processed_mashup_data.append(converted_row)
    mashup_df = pd.DataFrame(processed_mashup_data)
    return mashup_df

def preprocess_api_csv(api_path):
    print("Processing raw API data...")
    processed_api_data = []
    with open(api_path, mode='r', encoding='utf-8') as csv_file:

        csv_reader = csv.DictReader(csv_file)


        for row in csv_reader:

            converted_row = {
                'apiname': row['APIName'].strip().lower(),
                'desc': row['descr'].strip(),
                'primary_category': row['primary_category'].strip().lower(),
                'sub_category': row['sub_primary_category'].strip().lower().split(', '),
                'all_category': " ".join(row['tags'].strip().lower().split('###'))
            }

            processed_api_data.append(converted_row)
    api_df = pd.DataFrame(processed_api_data)
    return api_df
