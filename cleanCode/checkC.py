import pandas as pd


def merge_csv_files(file1, file2, output_file):
    # Loading csv file
    df1 = pd.read_csv(file1)
    df2 = pd.read_csv(file2)

    # Merge two dataframes based on 'User-ID' column
    merged_df = pd.merge(df1, df2, on='User-ID', how='outer',
                         suffixes=('_old', '_new'))

    # Iterate through each column and perform blank value filling and selection logic
    for column in merged_df.columns:
        if column.endswith('_old'):
            column_new = column.replace('_old', '_new')
            '''
            Only use the values from the new dataset if the values in the new dataset 
            are non-empty, otherwise use the values from the old dataset
            '''
            merged_df[column] = merged_df[column_new].combine_first(
                merged_df[column])

    # Delete temporary column
    merged_df.drop(columns=[col for col in merged_df if col.endswith('_new')],
                   inplace=True)

    # Rename column to original name
    merged_df.columns = [col.replace('_old', '') for col in merged_df.columns]

    # Save to new CSV file
    merged_df.to_csv(output_file, index=False)
    print(f"合并后的文件已保存为: {output_file}")



# File path
file1 = 'BX-Users.csv'  
file2 = 'BX-NewBooksUsers.csv' 
output_file = 'OTU.csv' 

data3 = merge_csv_files(file1, file2, output_file)
