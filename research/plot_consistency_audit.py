"""Optional static figure; requires matplotlib. Run from the repository root."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    directory=Path('research/neurips2026-consistency-audit')
    results=json.loads((directory/'summary.json').read_text())
    names=list(results)
    correct=[results[n]['accepted_correct'] for n in names]
    wrong=[results[n]['accepted_wrong'] for n in names]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
    fig,ax=plt.subplots(figsize=(10,5.7))
    fig.patch.set_facecolor('#f7f8fa'); ax.set_facecolor('#f7f8fa')
    ax.barh(names,correct,color='#168078',label='Correct original answer')
    ax.barh(names,wrong,left=correct,color='#c45d48',label='Wrong original answer')
    for i,(a,b) in enumerate(zip(correct,wrong)):
        if a: ax.text(a/2,i,str(a),ha='center',va='center',color='white',fontweight='bold')
        if b: ax.text(a+b/2,i,str(b),ha='center',va='center',color='white',fontweight='bold')
        ax.text(a+b+.15,i,f'{a+b}/60 retained',va='center',fontsize=10)
    ax.invert_yaxis(); ax.set_xlim(0,10.2); ax.set_xticks(range(0,10,2))
    ax.set_xlabel('Groups retained by unanimous equivalent-input agreement')
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.legend(loc='lower right',frameon=False,fontsize=9)
    fig.suptitle('Agreement still admits wrong answers',x=.13,ha='left',fontsize=19,fontweight='bold')
    fig.text(.13,.905,'Qwen3-0.6B | saved-output audit | each run reuses the same 60 groups',fontsize=10,color='#475569')
    fig.text(.13,.035,'Exploratory only: 3 test templates, 2 training seeds, baseline format/truncation failures.\nThe gate excludes gold labels and fact edits. No new inference; no generalization claim.',fontsize=9,color='#475569')
    fig.subplots_adjust(top=.84,bottom=.19,left=.14,right=.97)
    fig.savefig(directory/'retained-answers.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
