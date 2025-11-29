import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency
import matplotlib.pyplot as plt

class ProportionalStratifiedSampling:
    def __init__(self, data, strat_vars):
        self.data = data
        self.strat_vars = strat_vars

    def fill_missing_values(self):
        for column in self.strat_vars:
            self.data[column] = self.data[column].fillna('other')


    def calculate_proportions(self):
        proportions = {}
        for var in self.strat_vars:
            proportions[var] = self.data[var].value_counts(normalize=True)
        return proportions

    def sample_data(self, sample_fraction):
        sampled_data = pd.DataFrame()
        for var in self.strat_vars:
            stratified_sample = (
                self.data.groupby(var)
                .apply(lambda x: x.sample(frac=sample_fraction, random_state=1))
                .reset_index(drop=True)
            )
            sampled_data = pd.concat([sampled_data, stratified_sample])
        return sampled_data.drop_duplicates().reset_index(drop=True)

    def validate_sample(self, sampled_data):
        for var in self.strat_vars:
            observed = self.data[var].value_counts()
            expected = sampled_data[var].value_counts().reindex(observed.index, fill_value=0)
            chi2, p, dof, _ = chi2_contingency([observed, expected])
            print(f"Chi-squared test for {var}: chi2 = {chi2:.3f}, p-value = {p:.3f}")

    def plot_distributions(self, sampled_data):
        for var in self.strat_vars:
            full_counts = self.data[var].value_counts(normalize=True)
            sample_counts = sampled_data[var].value_counts(normalize=True)
            comparison_df = pd.DataFrame({'Full Dataset': full_counts, 'Sampled Data': sample_counts})
            comparison_df.plot(kind='bar', title=f'Comparison of {var} Distribution', figsize=(10, 5))
            plt.ylabel('Proportion')
            plt.show()


"""
# Usage example
data = pd.read_csv('full1.csv')  # Adjust to your specific file path
strat_vars = ['Age Group', 'Closest Country', 'Closest Common State', 'Closest Common City']

sampler = ProportionalStratifiedSampling(data, strat_vars)
sampler.fill_missing_values()
sampled_data = sampler.sample_data(0.1)


sampler.validate_sample(sampled_data)
sampler.plot_distributions(sampled_data)
"""