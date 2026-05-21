import json
import os

def create_a100_notebook():
    in_nb = "/Users/mananawasthi/option_B/icml_ablation_study.ipynb"
    out_nb = "/Users/mananawasthi/option_B/a100_icml_ablation_study.ipynb"
    
    print(f"[Cloner] Loading source notebook: {in_nb}")
    with open(in_nb, "r") as f:
        nb = json.load(f)
        
    # Define Google Drive markdown description cell
    md_cell = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Persistent Storage and Google Drive Exporter\n",
            "\n",
            "This final cell is configured for cloud GPU and Google Colab environments. It programmatically secures your results by:\n",
            "1. Detecting if running on **Google Colab** and auto-mounting your **Google Drive**.\n",
            "2. Creating a permanent target results directory: `icml_ablation_results`.\n",
            "3. Serializing and saving your multi-seed accuracy/F1 performance values as `statistical_results.json`.\n",
            "4. Copying all **five 300 DPI publication-grade vector plots** directly to your Drive.\n",
            "5. Automatically exporting a **pre-formatted LaTeX table** (`icml_results_table.tex`) with exact statistical means, standard deviations, and paired t-test p-values, ready for instant copy-pasting into your scientific paper LaTeX draft."
        ]
    }
    
    # Define Google Drive code exporter cell
    code_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# --- GOOGLE DRIVE & LOCAL DRIVE PERSISTENCE STORAGE ---\n",
            "import os\n",
            "import shutil\n",
            "import json\n",
            "import numpy as np\n",
            "import scipy.stats as stats\n",
            "\n",
            "# Default storage folder name\n",
            "drive_path = \"./icml_ablation_results\"\n",
            "\n",
            "# 1. Programmatically detect and mount Google Drive if executing in Google Colab\n",
            "try:\n",
            "    from google.colab import drive\n",
            "    print(\"[Storage] Google Colab detected! Programmatically mounting Google Drive...\")\n",
            "    drive.mount('/content/drive', force_remount=True)\n",
            "    drive_path = \"/content/drive/MyDrive/icml_ablation_results\"\n",
            "except ImportError:\n",
            "    print(\"[Storage] Local GPU Server / Jupyter environment detected. Saving outputs to local workspace.\")\n",
            "\n",
            "# 2. Ensure results target folder exists\n",
            "os.makedirs(drive_path, exist_ok=True)\n",
            "print(f\"[Storage] Target destination directory secured: {drive_path}\")\n",
            "\n",
            "# 3. Save raw statistics and seed outputs to JSON\n",
            "stats_file = os.path.join(drive_path, \"statistical_results.json\")\n",
            "serializable_results = {}\n",
            "for k, (accs, f1s) in benchmark_results.items():\n",
            "    serializable_results[k] = {\n",
            "        \"accuracy_seeds\": [float(x) for x in accs],\n",
            "        \"f1_seeds\": [float(x) for x in f1s],\n",
            "        \"accuracy_mean\": float(np.mean(accs)),\n",
            "        \"accuracy_std\": float(np.std(accs)),\n",
            "        \"f1_mean\": float(np.mean(f1s)),\n",
            "        \"f1_std\": float(np.std(f1s))\n",
            "    }\n",
            "\n",
            "with open(stats_file, \"w\") as f:\n",
            "    json.dump(serializable_results, f, indent=4)\n",
            "print(f\"[Storage] Saved raw JSON benchmark statistics to: {stats_file}\")\n",
            "\n",
            "# 4. Copy all generated 300 DPI publication plots to Drive/Storage\n",
            "visuals = [\n",
            "    \"icml_performance_bars.png\",\n",
            "    \"icml_cka_heatmaps.png\",\n",
            "    \"icml_svd_decay.png\",\n",
            "    \"icml_attention_entropy.png\",\n",
            "    \"icml_sweep_heatmap.png\"\n",
            "]\n",
            "\n",
            "for visual in visuals:\n",
            "    if os.path.exists(visual):\n",
            "        dest = os.path.join(drive_path, visual)\n",
            "        shutil.copy(visual, dest)\n",
            "        print(f\"[Storage] Copied visual plot '{visual}' -> '{dest}'\")\n",
            "    else:\n",
            "        print(f\"[Warning] Visual plot '{visual}' was not found in current directory to copy.\")\n",
            "\n",
            "# 5. Export pre-formatted LaTeX Table for direct paper drafting\n",
            "latex_file = os.path.join(drive_path, \"icml_results_table.tex\")\n",
            "with open(latex_file, \"w\") as f:\n",
            "    f.write(\"% ====================================================================\\n\")\n",
            "    f.write(\"% ICML ABLATION STUDY RESULTS LATEX TABLE (AUTO-GENERATED)\\n\")\n",
            "    f.write(\"% ====================================================================\\n\")\n",
            "    f.write(\"\\\\begin{table}[t]\\n\")\n",
            "    f.write(\"\\\\centering\\n\")\n",
            "    f.write(\"\\\\caption{Statistical comparison of layer fusion strategies on SST-2 over 5 seeds.}\\n\")\n",
            "    f.write(\"\\\\label{tab:ablation_results}\\n\")\n",
            "    f.write(\"\\\\begin{tabular}{lccc}\\n\")\n",
            "    f.write(\"\\\\toprule\\n\")\n",
            "    f.write(\"Architecture & Accuracy (Mean $\\\\pm$ Std) & F1-Score (Mean $\\\\pm$ Std) & $p$-value \\\\\\\\\")\n",
            "    f.write(\"\\n\")\n",
            "    f.write(\"\\\\midrule\\n\")\n",
            "    \n",
            "    ours_accs = benchmark_results[\"Residual Triadic (Ours)\"][0]\n",
            "    for name, (accs, f1s) in benchmark_results.items():\n",
            "        mu_acc, std_acc = np.mean(accs), np.std(accs)\n",
            "        mu_f1, std_f1 = np.mean(f1s), np.std(f1s)\n",
            "        if name != \"Residual Triadic (Ours)\":\n",
            "            p_val = stats.ttest_rel(ours_accs, accs).pvalue\n",
            "            p_str = f\"{p_val:.5f}\" if p_val >= 0.001 else \"$< 0.001$\"\n",
            "        else:\n",
            "            p_str = \"N/A\"\n",
            "        \n",
            "        # Highlight our best model in bold\n",
            "        if \"Ours\" in name:\n",
            "            f.write(f\"\\\\textbf{{{name}}} & \\\\textbf{{{mu_acc:.4f} $\\\\pm$ {std_acc:.4f}}} & \\\\textbf{{{mu_f1:.4f} $\\\\pm$ {std_f1:.4f}}} & {p_str} \\\\\\\\\")\n",
            "            f.write(\"\\n\")\n",
            "        else:\n",
            "            f.write(f\"{name} & {mu_acc:.4f} $\\\\pm$ {std_acc:.4f} & {mu_f1:.4f} $\\\\pm$ {std_f1:.4f} & {p_str} \\\\\\\\\")\n",
            "            f.write(\"\\n\")\n",
            "            \n",
            "    f.write(\"\\\\bottomrule\\n\")\n",
            "    f.write(\"\\\\end{tabular}\\n\")\n",
            "    f.write(\"\\\\end{table}\\n\")\n",
            "print(f\"[Storage] Exported pre-formatted LaTeX table to: {latex_file}\")\n",
            "print(\"\\n[Storage Status: ALL RESULTS PERSISTED IN TARGET GOOGLE DRIVE / LOCAL DIRECTORY]\")\n"
        ]
    }
    
    # Append the new cells
    nb["cells"].append(md_cell)
    nb["cells"].append(code_cell)
    
    # Save the new notebook
    with open(out_nb, "w") as f:
        json.dump(nb, f, indent=1)
        
    print(f"[Cloner] Successfully saved new A100-ready notebook to: {out_nb}")

if __name__ == "__main__":
    create_a100_notebook()
