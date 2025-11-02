"""
Display Selected Features from CICIDS2017 with Formatted Table
Generates CSV, formatted table, and HTML versions for research papers
"""

import pandas as pd
import os

def display_selected_features():
    """Display the selected features in multiple formats"""
    
    # Check if file exists
    ranking_file = 'cicids2017_feature_rankings.csv'
    
    if not os.path.exists(ranking_file):
        print(f"Error: File not found - {ranking_file}")
        print("\nPlease run the test first:")
        print("  python test_cicids_windows.py")
        return
    
    # Load rankings
    df = pd.read_csv(ranking_file)
    
    print("\n" + "=" * 100)
    print("SELECTED 32 FEATURES FROM CICIDS2017 DATASET")
    print("=" * 100)
    print(f"\nTotal features selected: {len(df)}")
    print("\n" + "=" * 100)
    
    # ========================================================================
    # 1. DISPLAY FORMATTED TABLE WITH BORDERS (For document pasting)
    # ========================================================================
    
    print("\nFORMATTED TABLE (Copy this for your paper):")
    print("=" * 100)
    
    # Create header
    header = f"| {'No.':<4} | {'Feature':<45} | {'IG_Score':<12} | {'CRF_Score':<12} | {'Combined_Rank':<14} |"
    separator = "+" + "-" * 6 + "+" + "-" * 47 + "+" + "-" * 14 + "+" + "-" * 14 + "+" + "-" * 16 + "+"
    
    print(separator)
    print(header)
    print(separator)
    
    # Display all rows
    for idx, row in df.iterrows():
        no = idx + 1
        feature = row['Feature']
        ig_score = row['IG_Score']
        crf_score = row['CRF_Score']
        combined = row['Combined_Rank']
        
        print(f"| {no:<4} | {feature:<45} | {ig_score:<12.6f} | {crf_score:<12.6f} | {combined:<14.6f} |")
    
    print(separator)
    
    # ========================================================================
    # 2. SAVE TO CSV FILE (For Excel import)
    # ========================================================================
    
    csv_file = 'selected_32_features.csv'
    df_output = df[['Feature', 'IG_Score', 'CRF_Score', 'Combined_Rank']].copy()
    df_output.insert(0, 'No.', range(1, len(df_output) + 1))
    df_output.to_csv(csv_file, index=False, float_format='%.6f')
    
    print(f"\nCSV file saved: {csv_file}")
    
    # ========================================================================
    # 3. SAVE FORMATTED TABLE TO TEXT FILE (For easy copy-paste)
    # ========================================================================
    
    txt_file = 'selected_32_features_table.txt'
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("TABLE: SELECTED 32 FEATURES FROM CICIDS2017 DATASET\n")
        f.write("=" * 100 + "\n\n")
        
        f.write(separator + "\n")
        f.write(header + "\n")
        f.write(separator + "\n")
        
        for idx, row in df.iterrows():
            no = idx + 1
            f.write(f"| {no:<4} | {row['Feature']:<45} | {row['IG_Score']:<12.6f} | {row['CRF_Score']:<12.6f} | {row['Combined_Rank']:<14.6f} |\n")
        
        f.write(separator + "\n")
        
        # Add statistics
        f.write("\n" + "=" * 100 + "\n")
        f.write("STATISTICS\n")
        f.write("=" * 100 + "\n\n")
        
        f.write(f"IG_Score:       Min={df['IG_Score'].min():.6f}, Max={df['IG_Score'].max():.6f}, Mean={df['IG_Score'].mean():.6f}\n")
        f.write(f"CRF_Score:      Min={df['CRF_Score'].min():.6f}, Max={df['CRF_Score'].max():.6f}, Mean={df['CRF_Score'].mean():.6f}\n")
        f.write(f"Combined_Rank:  Min={df['Combined_Rank'].min():.6f}, Max={df['Combined_Rank'].max():.6f}, Mean={df['Combined_Rank'].mean():.6f}\n")
    
    print(f"Formatted table saved: {txt_file}")
    
    # ========================================================================
    # 4. SAVE TO HTML TABLE (For direct paste into Word/LaTeX)
    # ========================================================================
    
    html_file = 'selected_32_features_table.html'
    
    html_content = """
<!DOCTYPE html>
<html>
<head>
    <style>
        table {
            border-collapse: collapse;
            width: 100%;
            font-family: Arial, sans-serif;
            font-size: 12px;
        }
        th {
            background-color: #4472C4;
            color: white;
            padding: 10px;
            text-align: left;
            border: 1px solid #000;
            font-weight: bold;
        }
        td {
            padding: 8px;
            border: 1px solid #000;
            text-align: left;
        }
        tr:nth-child(even) {
            background-color: #D9E2F3;
        }
        tr:nth-child(odd) {
            background-color: #FFFFFF;
        }
        .number-col {
            text-align: center;
            width: 50px;
        }
        .score-col {
            text-align: right;
        }
        caption {
            caption-side: top;
            font-weight: bold;
            font-size: 14px;
            padding: 10px;
            text-align: left;
        }
    </style>
</head>
<body>
    <table>
        <caption>Table: Selected 32 Features from CICIDS2017 Dataset</caption>
        <thead>
            <tr>
                <th class="number-col">No.</th>
                <th>Feature</th>
                <th class="score-col">IG Score</th>
                <th class="score-col">CRF Score</th>
                <th class="score-col">Combined Rank</th>
            </tr>
        </thead>
        <tbody>
"""
    
    for idx, row in df.iterrows():
        no = idx + 1
        html_content += f"""            <tr>
                <td class="number-col">{no}</td>
                <td>{row['Feature']}</td>
                <td class="score-col">{row['IG_Score']:.6f}</td>
                <td class="score-col">{row['CRF_Score']:.6f}</td>
                <td class="score-col">{row['Combined_Rank']:.6f}</td>
            </tr>
"""
    
    html_content += """        </tbody>
    </table>
    <br>
    <p><strong>Statistics:</strong></p>
    <p>IG Score: Min={:.6f}, Max={:.6f}, Mean={:.6f}</p>
    <p>CRF Score: Min={:.6f}, Max={:.6f}, Mean={:.6f}</p>
    <p>Combined Rank: Min={:.6f}, Max={:.6f}, Mean={:.6f}</p>
</body>
</html>
""".format(
        df['IG_Score'].min(), df['IG_Score'].max(), df['IG_Score'].mean(),
        df['CRF_Score'].min(), df['CRF_Score'].max(), df['CRF_Score'].mean(),
        df['Combined_Rank'].min(), df['Combined_Rank'].max(), df['Combined_Rank'].mean()
    )
    
    with open(html_file, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"HTML table saved: {html_file}")
    
    # ========================================================================
    # 5. CREATE LATEX TABLE (For LaTeX papers)
    # ========================================================================
    
    latex_file = 'selected_32_features_table.tex'
    
    with open(latex_file, 'w', encoding='utf-8') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Selected 32 Features from CICIDS2017 Dataset}\n")
        f.write("\\label{tab:selected_features}\n")
        f.write("\\begin{tabular}{|c|l|c|c|c|}\n")
        f.write("\\hline\n")
        f.write("\\textbf{No.} & \\textbf{Feature} & \\textbf{IG Score} & \\textbf{CRF Score} & \\textbf{Combined Rank} \\\\\n")
        f.write("\\hline\n")
        
        for idx, row in df.iterrows():
            no = idx + 1
            feature = row['Feature'].replace('_', '\\_')  # Escape underscores
            f.write(f"{no} & {feature} & {row['IG_Score']:.6f} & {row['CRF_Score']:.6f} & {row['Combined_Rank']:.6f} \\\\\n")
            if no % 10 == 0:  # Add hline every 10 rows
                f.write("\\hline\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print(f"LaTeX table saved: {latex_file}")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    
    print("\n" + "=" * 100)
    print("OUTPUT FILES CREATED")
    print("=" * 100)
    print("\n1. selected_32_features.csv")
    print("   - Standard CSV format")
    print("   - Open in Excel/Google Sheets")
    print("   - Copy and paste into your document")
    
    print("\n2. selected_32_features_table.txt")
    print("   - Formatted ASCII table with borders")
    print("   - Copy entire table for plain text documents")
    
    print("\n3. selected_32_features_table.html")
    print("   - Professional HTML table with styling")
    print("   - Open in browser and copy to Word/PowerPoint")
    print("   - Preserves formatting and borders")
    
    print("\n4. selected_32_features_table.tex")
    print("   - LaTeX table format")
    print("   - Include in LaTeX research papers")
    
    print("\n" + "=" * 100)
    print("HOW TO USE IN YOUR PAPER")
    print("=" * 100)
    
    print("\nFor Microsoft Word:")
    print("  1. Open 'selected_32_features_table.html' in browser")
    print("  2. Select and copy the table")
    print("  3. Paste into Word (keeps formatting)")
    
    print("\nFor Excel:")
    print("  1. Open 'selected_32_features.csv' in Excel")
    print("  2. Format as table (Insert > Table)")
    print("  3. Copy and paste into your document")
    
    print("\nFor LaTeX:")
    print("  1. Copy contents of 'selected_32_features_table.tex'")
    print("  2. Paste into your .tex file")
    
    print("\nFor Plain Text:")
    print("  1. Open 'selected_32_features_table.txt'")
    print("  2. Copy the formatted table")
    print("  3. Paste anywhere")
    
    print("\n" + "=" * 100)
    
    # Statistics
    print("\nSTATISTICS:")
    print(f"  IG Score:       Min={df['IG_Score'].min():.6f}, Max={df['IG_Score'].max():.6f}, Mean={df['IG_Score'].mean():.6f}")
    print(f"  CRF Score:      Min={df['CRF_Score'].min():.6f}, Max={df['CRF_Score'].max():.6f}, Mean={df['CRF_Score'].mean():.6f}")
    print(f"  Combined Rank:  Min={df['Combined_Rank'].min():.6f}, Max={df['Combined_Rank'].max():.6f}, Mean={df['Combined_Rank'].mean():.6f}")
    
    print("\n" + "=" * 100)
    
    return df


if __name__ == '__main__':
    """Display selected features in CSV format"""
    
    print("\n" + "=" * 80)
    print("CICIDS2017 FEATURE ENGINEERING - SELECTED FEATURES")
    print("=" * 80)
    
    try:
        df = display_selected_features()
        
        if df is not None:
            print("\nThese 32 features will be used for:")
            print("  1. Fuzzy SVM training (Algorithm 1a)")
            print("  2. CNN training (Algorithm 2)")
            print("  3. Final intrusion detection and classification")
            
            print("\nFeature Selection Method:")
            print("  - Information Gain Ratio (IGR) - Equation 3")
            print("  - Conditional Random Fields (CRF) - Equations 4-7")
            print("  - Combined ranking with alpha=0.5 - Equation 8")
            
            print("\n" + "=" * 80)
            print("Ready to proceed to Step 6: Fuzzy SVM Implementation")
            print("=" * 80)
            
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()