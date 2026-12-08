import numpy as np
import scipy
import pingouin as pg
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from util_func_dbm import *

dir_data = '../at_home_data'
dir_data_lab = '../behavioural_data'

df_lab_rec = []
df_train_rec = []

sns.set_palette('rocket')

# Correct repeated session-number labels in the downloaded at-home files.
# The corrected numbers follow the order in which each participant completed them.
at_home_session_corrections = {
    'sub_134_perc_sess_001_part_001_date_2026_08_05_data.csv': 1,
    'sub_134_perc_sess_001_part_001_date_2026_08_06_data.csv': 2,
    'sub_134_perc_sess_002_part_001_date_2026_08_07_data.csv': 3,
    'sub_134_perc_sess_003_part_001_date_2026_08_13_data.csv': 4,
    'sub_134_perc_sess_004_part_001_date_2026_08_14_data.csv': 5,
    'sub_134_perc_sess_005_part_001_date_2026_08_16_data.csv': 6,
    'sub_134_perc_sess_006_part_001_date_2026_08_19_data.csv': 7,
    'sub_134_perc_sess_007_part_001_date_2026_08_20_data.csv': 8,
    'sub_134_perc_sess_007_part_002_date_2026_08_20_data.csv': 8,
    'sub_134_perc_sess_008_part_001_date_2026_08_23_data.csv': 9,
    'sub_134_perc_sess_009_part_001_date_2026_08_25_data.csv': 10,
    'sub_134_perc_sess_010_part_001_date_2026_08_29_data.csv': 11,
    'sub_134_perc_sess_011_part_001_date_2026_08_30_data.csv': 12,
    'sub_134_perc_sess_012_part_001_date_2026_09_01_data.csv': 13,
    'sub_134_perc_sess_013_part_001_date_2026_09_02_data.csv': 14,
    'sub_134_perc_sess_014_part_001_date_2026_09_03_data.csv': 15,
    'sub_134_perc_sess_015_part_001_date_2026_09_08_data.csv': 16,
    'sub_134_perc_sess_016_part_001_date_2026_09_11_data.csv': 17,
    'sub_134_perc_sess_017_part_001_date_2026_09_13_data.csv': 18,
    'sub_134_perc_sess_018_part_001_date_2026_09_15_data.csv': 19,
    'sub_134_perc_sess_019_part_001_date_2026_09_17_data.csv': 20,
    'sub_134_perc_sess_020_part_001_date_2026_09_20_data.csv': 21,

    'sub_482_perc_sess_001_part_001_date_2026_08_07_data.csv': 1,
    'sub_482_perc_sess_001_part_001_date_2026_08_09_data.csv': 2,
    'sub_482_perc_sess_002_part_001_date_2026_08_10_data.csv': 3,
    'sub_482_perc_sess_002_part_001_date_2026_08_15_data.csv': 4,
    'sub_482_perc_sess_003_part_001_date_2026_08_16_data.csv': 5,
    'sub_482_perc_sess_003_part_001_date_2026_08_17_data.csv': 6,
    'sub_482_perc_sess_003_part_001_date_2026_08_19_data.csv': 7,
    'sub_482_perc_sess_003_part_001_date_2026_08_23_data.csv': 8,
    'sub_482_perc_sess_003_part_001_date_2026_08_24_data.csv': 9,
    'sub_482_perc_sess_004_part_001_date_2026_08_29_data.csv': 10,
    'sub_482_perc_sess_005_part_001_date_2026_08_30_data.csv': 11,
    'sub_482_perc_sess_006_part_001_date_2026_08_31_data.csv': 12,
    'sub_482_perc_sess_007_part_001_date_2026_09_05_data.csv': 13,
    'sub_482_perc_sess_008_part_001_date_2026_09_06_data.csv': 14,
    'sub_482_perc_sess_009_part_001_date_2026_09_07_data.csv': 15,
    'sub_482_perc_sess_010_part_001_date_2026_09_11_data.csv': 16,
    'sub_482_perc_sess_011_part_001_date_2026_09_13_data.csv': 17,
    'sub_482_perc_sess_012_part_001_date_2026_09_14_data.csv': 18,
    'sub_482_perc_sess_013_part_001_date_2026_09_19_data.csv': 19,
    'sub_482_perc_sess_014_part_001_date_2026_09_20_data.csv': 20,
    'sub_482_perc_sess_015_part_001_date_2026_09_21_data.csv': 21,

    'sub_998_perc_sess_001_part_001_date_2026_08_31_data.csv': 8,
    'sub_998_perc_sess_002_part_001_date_2026_09_01_data.csv': 9,
    'sub_998_perc_sess_003_part_001_date_2026_09_06_data.csv': 10,
    'sub_998_perc_sess_004_part_001_date_2026_09_07_data.csv': 11,
    'sub_998_perc_sess_005_part_001_date_2026_09_09_data.csv': 12,
    'sub_998_perc_sess_005_part_002_date_2026_09_09_data.csv': 12,
    'sub_998_perc_sess_005_part_003_date_2026_09_09_data.csv': 12,
    'sub_998_perc_sess_006_part_001_date_2026_09_13_data.csv': 13,
    'sub_998_perc_sess_008_part_001_date_2026_09_14_data.csv': 14,
    'sub_998_perc_sess_009_part_001_date_2026_09_15_data.csv': 15,
    'sub_998_perc_sess_010_part_001_date_2026_09_18_data.csv': 16,
    'sub_998_perc_sess_011_part_001_date_2026_09_20_data.csv': 17,
    'sub_998_perc_sess_012_part_001_date_2026_09_22_data.csv': 18,

}

for fd in os.listdir(dir_data_lab):
    dir_data_lab_fd = os.path.join(dir_data_lab, fd)
    if os.path.isdir(dir_data_lab_fd):
        for fs in os.listdir(dir_data_lab_fd):
            f_full_path = os.path.join(dir_data_lab_fd, fs)
            if os.path.isfile(f_full_path) and fs.endswith('.csv'):

                    df = pd.read_csv(f_full_path)

                    if fs == 'sub_875_pace_2026_s2_sess_001_part_001_date_2026_08_28_data.csv':
                        df['session_num'] = 4

                    # Participant 998 completed lab session 4 under ID 444.
                    if fs == 'sub_444_perc_sess_001_part_001_date_2026_09_03_data.csv':
                        df['subject_id'] = 998
                        df['session_num'] = 4

                    # This later file is therefore lab session 5.
                    if fs == 'sub_998_perc_sess_004_part_001_date_2026_09_09_data.csv':
                        df['session_num'] = 5

                    df['f_name'] = fs
                    df_lab_rec.append(df)

# not reading in cp task
for fd in os.listdir(dir_data):
    dir_data_fd = os.path.join(dir_data, fd)
    if os.path.isdir(dir_data_fd):
        for fs in os.listdir(dir_data_fd):
            f_full_path = os.path.join(dir_data_fd, fs)
            if os.path.isfile(f_full_path) and 'task_cp_' not in fs:
                
                df = pd.read_csv(f_full_path)
                df['f_name'] = fs

                if fs in at_home_session_corrections:
                    df['session_num'] = at_home_session_corrections[fs]

                df_train_rec.append(df)

d_lab = pd.concat(df_lab_rec, ignore_index=True)
d_home = pd.concat(df_train_rec, ignore_index=True)

# Participant 875's lab session 4 had incorrect probe trials.
# Keep their training trials, but remove only their probe/test trials.
d_lab = d_lab[
    ~((d_lab['subject_id'] == 875) &
      (d_lab['session_num'] == 4) &
      (d_lab['phase'] == 'test'))].copy()

# NOTE: create dfs
block_size = 25

d_lab = d_lab.sort_values(['subject_id', 'session_num', 'session_part',
                             'trial']).reset_index(drop=True)
d_lab['acc'] = (d_lab['cat'] == d_lab['resp']).astype(int)
d_lab['trial'] = d_lab.groupby(['subject_id', 'session_num']).cumcount()
d_lab['n_trials'] = d_lab.groupby(['subject_id', 'session_num'])['trial'].transform('count')
d_lab['block'] = d_lab.groupby(['subject_id', 'session_num'])['trial'].transform(lambda x: x // block_size)
d_lab['session_num'] = d_lab['session_num'].map({
    1: 1,
    2: 5,
    3: 9,
    4: 13,
    5: 17,
    6: 21,
    7: 25,
    8: 29
})
d_lab['session_type'] = 'Lab'

d_home = d_home.sort_values(['subject_id', 'session_num', 'session_part',
                               'trial']).reset_index(drop=True)
d_home['acc'] = (d_home['cat'] == d_home['resp']).astype(int)
d_home['trial'] = d_home.groupby(['subject_id', 'session_num']).cumcount()
d_home['n_trials'] = d_home.groupby(['subject_id', 'session_num'])['trial'].transform('count')
d_home['block'] = d_home.groupby(['subject_id', 'session_num'])['trial'].transform(lambda x: x // block_size)
d_home['session_num'] = d_home['session_num'] + ((d_home['session_num'] - 1) // 3) + 1
d_home['session_type'] = 'Training'

# merge all dataframes inserting np.nan into columns that don't exist in a particular dataframe
d_all = pd.concat([d_home, d_lab], ignore_index=True, sort=False)

# aggregate data for upcoming figures
dd_all = (d_all.groupby(['subject_id', 'session_num', 'session_type', 'phase', 'probe_condition'],
          as_index=False)[['acc', 'rt']].mean())

pal = sns.color_palette('rocket', 6)
mid3 = pal[1:4]
back2 = pal[4:6]

# NOTE: Figure --- accuracy across all session types
fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(8, 8))

sns.pointplot(data=dd_all[dd_all['phase']=='train'], 
              x='session_num', 
              y='acc', 
              hue='session_type',
              errorbar=('se'), 
              palette=mid3, 
              ax=ax[0, 0])

sns.pointplot(data=dd_all[dd_all['phase']=='test'], 
              x='session_num', 
              y='acc', 
              hue='probe_condition',
              dodge=0.25, 
              errorbar=('se'), 
              palette=back2, 
              ax=ax[0, 0])

[x.set_xticks(np.arange(0, dd_all['session_num'].max(), 1)) for x in ax.flatten()]
ax[0 ,0].set_title('Mean Accuracy Across Days per Session Type', fontsize=16)
ax[0, 0].set_xlabel('Day')
ax[0, 0].set_ylabel('Accuracy (Proportion Correct)')
ax[0, 0].legend(loc='lower right')
plt.show()

#plt.savefig('../figures/accuracy_across_days.png', dpi=300)
#plt.close()

# NOTE: Figure --- reaction time across all session types
fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(8, 8))

sns.pointplot(data=dd_all[dd_all['phase']=='train'], 
              x='session_num', 
              y='rt', 
              hue='session_type',
              errorbar=('se'), 
              palette=mid3, 
              ax=ax[0, 0])

sns.pointplot(data=dd_all[dd_all['phase']=='test'], 
              x='session_num', 
              y='rt', 
              hue='probe_condition',
              dodge=0.25, 
              errorbar=('se'), 
              palette=back2, 
              ax=ax[0, 0])

[x.set_xticks(np.arange(0, dd_all['session_num'].max(), 1)) for x in ax.flatten()]
ax[0 ,0].set_title('Mean Reaction Times Across Days per Session Type', fontsize=16)
ax[0, 0].set_xlabel('Day')
ax[0, 0].set_ylabel('Reaction Time (ms)')
ax[0, 0].legend(loc='upper right')
plt.show()

#plt.savefig('../figures/rts_across_days.png', dpi=300)
#plt.close()

# NOTE: Figure -- accuracy across all lab days (blocks)
d_lab_all = d_all[d_all['session_type'] == 'Lab'].copy()
d_lab_all['block_cont'] = ((d_lab_all['session_num'] - 1) * 26) + d_lab_all['block'] + 1

fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(15,8))

sns.pointplot(data=d_lab_all, 
              x='block_cont', 
              y='acc', 
              hue='probe_condition',
              errorbar='se', 
              scale=0.75, 
              ax=ax[0,0])
plt.tight_layout()
plt.show()

# NOTE: Figure --- accuracy per participant  
dd_all['subject_id'] = dd_all['subject_id'].astype('category')

fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(8, 8))

sns.lineplot(data=dd_all[dd_all['phase']=='train'], 
             x='session_num', 
             y='acc', 
             hue='subject_id',
             markers=True,
             palette='husl',
             ax=ax[0, 0])

sns.scatterplot(
    data=dd_all[dd_all['phase'] == 'train'],
    x='session_num',
    y='acc',
    hue='subject_id',
    style='session_type',
    palette='husl',
    markers={'Training': 'o', 'Lab': '^'},
    s=40,
    legend=False,
    ax=ax[0, 0])

[x.set_xticks(np.arange(0, dd_all['session_num'].max(), 1)) for x in ax.flatten()]
ax[0 ,0].set_title('Mean Accuracy Across Days per Session Type', fontsize=16)
ax[0, 0].set_xlabel('Day')
ax[0, 0].set_ylabel('Accuracy (Proportion Correct)')
ax[0, 0].legend(loc='lower right')
plt.show()

# NOTE: Stats -- anova across all days: does accuracy improve across days?
d_anova = d_all[~d_all['session_num'].isin(d_all[d_all['session_num']==22])]

res_anova = pg.rm_anova(data=d_anova,
                        dv='acc',
                        within='session_num',
                        subject='subject_id',
                        correction=True)

print('ANOVA \n', res_anova)

######################################################################

# NOTE: Figure -- calculating + plotting cost for accuracy and reaction time
test_start = (d_all['block'].where(d_all['phase'].eq('test'))
              .groupby([d_all['subject_id'], d_all['session_num']]).transform('min'))

keep = (d_all['phase'].eq('train') & d_all['block'].sub(test_start).isin([-2, -1]) |
        d_all['phase'].eq('test') & d_all['block'].sub(test_start).isin([0, 1]))

d_cost = d_all.loc[keep].copy()

dd = (d_cost.groupby(['subject_id', 'session_num', 'phase', 'probe_condition'])
      [['acc', 'rt']].mean().reset_index())

# accuracy
dd_wide_acc = (
  dd.pivot_table(
      index=['subject_id', 'session_num', 'probe_condition'],
      columns='phase',
      values='acc',
      aggfunc='mean'
  )
  .reset_index()
)

dd_wide_acc['diff_score'] = dd_wide_acc['train'] - dd_wide_acc['test']
dd_wide_acc['probe_condition'] = dd_wide_acc['probe_condition'].astype('category')
dd_wide_acc['subject_id'] = dd_wide_acc['subject_id'].astype('category')

# plot accuracy cost
fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(6, 6))
sns.pointplot(data=dd_wide_acc,
              x='session_num',
              y='diff_score',
              hue='probe_condition',
              errorbar='se',
              linestyle='none',
              palette=back2,
              dodge=True
)
plt.show()

# reaction times
dd_wide_rt = (
  dd.pivot_table(
      index=['subject_id', 'session_num', 'probe_condition'],
      columns='phase',
      values='rt',
      aggfunc='mean'
  )
  .reset_index()
)

# making it test - train to make +ve values
dd_wide_rt['diff_score'] = dd_wide_rt['test'] - dd_wide_rt['train']
dd_wide_rt['probe_condition'] = dd_wide_rt['probe_condition'].astype('category')
dd_wide_rt['subject_id'] = dd_wide_rt['subject_id'].astype('category')

# plot reaction time cost
fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(6, 6))
sns.pointplot(data=dd_wide_rt,
              x='session_num',
              y='diff_score',
              hue='probe_condition',
              errorbar='se',
              linestyle='none',
              dodge=True
)
plt.show()

# plot accuracy cost for each subject 
fig, ax = plt.subplots(1, 2, squeeze=False, figsize=(10, 5))
sns.lineplot(data=dd_wide_acc[dd_wide_acc['probe_condition'] == 90],
             x = 'session_num',
             y = 'diff_score',
             hue = 'subject_id',
             ax=ax[0, 0]
)
sns.lineplot(data=dd_wide_acc[dd_wide_acc['probe_condition'] == 180],
             x = 'session_num',
             y = 'diff_score',
             hue = 'subject_id',
             ax=ax[0, 1]
)
sns.move_legend(ax[0, 0], 'upper left', bbox_to_anchor=(1, 1))
sns.move_legend(ax[0, 1], 'upper left', bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.show()
plt.savefig('90vs180.png')
