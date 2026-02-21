import tkinter as tk
from tkinter import ttk, messagebox
import threading
import pandas as pd
import numpy as np
from fraud_detection import FraudDetectionSystem

class FraudApp:
    def __init__(self, root):
        self.root = root
        self.root.title("HDC Fraud Detection System")
        self.root.geometry("600x500")
        
        self.system = None
        self.df_full = None
        self.is_training = False
        self.threshold = 0.05   # Default Jaccard threshold (sparse HDC scale)
        
        self._setup_ui()
        
        # Start training in background
        self.status_var.set("Initializing & Training System... Please Wait.")
        threading.Thread(target=self._init_system, daemon=True).start()

    def _setup_ui(self):
        # Styles
        style = ttk.Style()
        style.configure("TLabel", font=("Helvetica", 11))
        style.configure("TButton", font=("Helvetica", 11))
        
        # Header
        header = ttk.Label(self.root, text="🛡️ Sparse HDC Credit Card Fraud Detection", font=("Helvetica", 16, "bold"))
        header.pack(pady=20)
        
        # Status Bar
        self.status_var = tk.StringVar(value="Ready")
        status_label = ttk.Label(self.root, textvariable=self.status_var, foreground="blue")
        status_label.pack(pady=5)
        
        # Main Frame
        frame = ttk.Frame(self.root, padding=20)
        frame.pack(fill=tk.BOTH, expand=True)
        
        # Input Section
        input_frame = ttk.LabelFrame(frame, text="Transaction Input", padding=15)
        input_frame.pack(fill=tk.X, pady=10)
        
        # Amount
        ttk.Label(input_frame, text="Amount ($):").grid(row=0, column=0, padx=5, pady=5, sticky="w")
        self.amount_entry = ttk.Entry(input_frame)
        self.amount_entry.insert(0, "100.0")
        self.amount_entry.grid(row=0, column=1, padx=5, pady=5, sticky="ew")
        
        # Type Simulation
        ttk.Label(input_frame, text="Simulate Pattern:").grid(row=1, column=0, padx=5, pady=5, sticky="w")
        self.type_var = tk.StringVar(value="Normal Pattern")
        type_combo = ttk.Combobox(input_frame, textvariable=self.type_var, state="readonly")
        type_combo['values'] = ("Normal Pattern", "Fraud Pattern")
        type_combo.grid(row=1, column=1, padx=5, pady=5, sticky="ew")
        
        # Generate Button
        self.gen_btn = ttk.Button(input_frame, text="Load Random Example", command=self._load_example, state="disabled")
        self.gen_btn.grid(row=2, column=1, pady=10, sticky="e")
        
        # Analysis Section
        action_frame = ttk.Frame(frame)
        action_frame.pack(fill=tk.X, pady=20)
        
        self.analyze_btn = ttk.Button(action_frame, text="Analyze Transaction", command=self._analyze, state="disabled")
        self.analyze_btn.pack(side=tk.TOP, fill=tk.X, ipady=5)
        
        # Result Section
        res_frame = ttk.LabelFrame(frame, text="Analysis Result", padding=15)
        res_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(res_frame, text="Jaccard Similarity Score:").pack(anchor="w")
        self.sim_bar = ttk.Progressbar(res_frame, orient="horizontal", length=100, mode="determinate")
        self.sim_bar.pack(fill=tk.X, pady=5)
        
        self.sim_label = ttk.Label(res_frame, text="0.0000")
        self.sim_label.pack(anchor="e")
        
        self.result_label = ttk.Label(res_frame, text="WAITING", font=("Helvetica", 14, "bold"), foreground="gray")
        self.result_label.pack(pady=10)
        
        # Details Section
        self.detail_var = tk.StringVar(value="")
        detail_label = ttk.Label(res_frame, textvariable=self.detail_var, foreground="#555", justify="center")
        detail_label.pack(pady=5)

    def _init_system(self):
        try:
            self.df_full = pd.read_csv('creditcard.csv')
            
            # Initialize
            self.system = FraudDetectionSystem(D=10000, n_bins=5, sparsity=0.02)
            
            # Train
            df_normal = self.df_full[self.df_full['Class'] == 0]
            self.system.train(df_normal, max_samples=5000)
            
            # Quick Test to get threshold
            # Take small sample
            test_mix = pd.concat([
                self.df_full[self.df_full['Class']==0].iloc[5000:5200],
                self.df_full[self.df_full['Class']==1].iloc[:30]
            ])
            res = self.system.test(test_mix)
            sim_n = res[res['actual']=='NORMAL']['sim'].mean()
            sim_f = res[res['actual']=='FRAUD']['sim'].mean()
            
            self.threshold = (sim_n + sim_f) / 2
            
            self.root.after(0, self._on_ready, sim_n, sim_f)
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))

    def _on_ready(self, sim_n, sim_f):
        self.status_var.set(f"System Ready. Threshold: {self.threshold:.4f} (Avg N:{sim_n:.3f}, F:{sim_f:.3f})")
        self.analyze_btn.config(state="normal")
        self.gen_btn.config(state="normal")

    def _load_example(self):
        if self.df_full is None: return
        
        target_class = 0 if self.type_var.get() == "Normal Pattern" else 1
        
        # Get random row
        row = self.system.get_random_sample(self.df_full, target_class)
        
        # Set Amount
        self.amount_entry.delete(0, tk.END)
        self.amount_entry.insert(0, str(row['Amount']))
        
        # Save current row structure for analysis
        self.current_row = row

    def _analyze(self):
        try:
            if not hasattr(self, 'current_row'):
                messagebox.showinfo("Info", "Please 'Load Random Example' first to set the base V1-V28 features.")
                return

            # Update amount from UI
            amt = float(self.amount_entry.get())
            self.current_row['Amount'] = amt
            
            # Predict
            sim = self.system.predict_one(self.current_row)
            
            # Update UI
            self.sim_bar['value'] = sim * 100
            self.sim_label.config(text=f"{sim:.4f}")
            
            explanation = f"Threshold: {self.threshold:.4f}\n"
            
            if self.system.direction == "normal_high":
                # Standard
                if sim >= self.threshold:
                    self.result_label.config(text="✅ NORMAL TRANSACTION", foreground="green")
                    explanation += f"Score ({sim:.4f}) >= Threshold ({self.threshold:.4f})\nClassified as NORMAL"
                else:
                    self.result_label.config(text="🚨 FRAUD DETECTED", foreground="red")
                    explanation += f"Score ({sim:.4f}) < Threshold ({self.threshold:.4f})\nClassified as FRAUD"
            else:
                # Inverted (Fraud is high sim)
                if sim >= self.threshold:
                    self.result_label.config(text="🚨 FRAUD DETECTED", foreground="red")
                    explanation += f"Score ({sim:.4f}) >= Threshold ({self.threshold:.4f})\nClassified as FRAUD (Inverted Logic)"
                else:
                    self.result_label.config(text="✅ NORMAL TRANSACTION", foreground="green")
                    explanation += f"Score ({sim:.4f}) < Threshold ({self.threshold:.4f})\nClassified as NORMAL"
            
            self.detail_var.set(explanation)
                
        except ValueError:
            messagebox.showerror("Error", "Invalid Amount")

if __name__ == "__main__":
    root = tk.Tk()
    app = FraudApp(root)
    root.mainloop()
