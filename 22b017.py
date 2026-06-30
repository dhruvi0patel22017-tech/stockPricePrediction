# stock_dashboard_predictor.py
# Simple Stock Price Prediction Dashboard with SQLite

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import os
import datetime
import warnings
import sqlite3  # ADDED: SQLite3 import
warnings.filterwarnings('ignore')

class StockDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("Stock Price Prediction Dashboard")
        self.root.geometry("1200x1000") 
        self.root.configure(bg='#f0f0f0')
        
        # Variables
        self.stock_symbol = tk.StringVar(value="Select Stock")
        self.model_type = tk.StringVar(value="Random Forest")
        self.status_text = tk.StringVar(value="Ready - Load stock data")
        self.test_size_value = tk.DoubleVar(value=20)
        self.pred_days_value = tk.IntVar(value=5)
        
        # Data storage
        self.data = None
        self.model = None
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.stock_files = []
        
        # Available models
        self.models = {
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
            "Linear Regression": LinearRegression()
        }
        
        # ADDED: Initialize database
        self.init_database()
        
        # Setup UI
        self.setup_dashboard()
        
        # Load available stocks after UI is created
        self.load_available_stocks()
        
        # ADDED: Bind close event
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    # ADDED: Database initialization method
    def init_database(self):
        try:
            self.conn = sqlite3.connect('stock_predictions.db')
            self.cursor = self.conn.cursor()
        
            # Check if table exists and has correct structure
            self.cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='predictions'")
            table_exists = self.cursor.fetchone()
            
            if table_exists:
                # Check if table has expected columns
                self.cursor.execute("PRAGMA table_info(predictions)")
                columns = [col[1] for col in self.cursor.fetchall()]
                
                # If table exists but has wrong structure, drop and recreate
                if 'stock_symbol' not in columns:
                    print("Table has wrong structure, recreating...")
                    self.cursor.execute("DROP TABLE IF EXISTS predictions")
                    table_exists = None
        
            if not table_exists:
                # Create predictions table with correct structure
                self.cursor.execute('''
                    CREATE TABLE predictions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        stock_symbol TEXT,
                        model_type TEXT,
                        prediction_date TEXT,
                        current_price REAL,
                        predicted_price REAL,
                        price_change REAL,
                        percentage_change REAL,
                        recommendation TEXT,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                self.conn.commit()
                print("Database table created successfully")
        
        except Exception as e:
            print(f"Database initialization error: {e}")
            # Try to recreate on error
            try:
                self.cursor.execute("DROP TABLE IF EXISTS predictions")
                self.cursor.execute('''
                    CREATE TABLE predictions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        stock_symbol TEXT,
                        model_type TEXT,
                        prediction_date TEXT,
                        current_price REAL,
                        predicted_price REAL,
                        price_change REAL,
                        percentage_change REAL,
                        recommendation TEXT,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                self.conn.commit()
                print("Database recreated successfully")
            except Exception as e2:
                print(f"Failed to recreate database: {e2}")
   
    # ADDED: Save prediction to database
    def save_prediction(self, stock, model, current_price, predicted_price, change_percent, recommendation):
        """Save prediction results to database"""
        try:
            price_change = predicted_price - current_price
            prediction_date = (datetime.datetime.now() + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
            
            self.cursor.execute('''
                INSERT INTO predictions 
                (stock_symbol, model_type, prediction_date, current_price, 
                 predicted_price, price_change, percentage_change, recommendation)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (stock, model, prediction_date, current_price, 
                  predicted_price, price_change, change_percent, recommendation))
            
            self.conn.commit()
            return True
        except Exception as e:
            print(f"Error saving prediction: {e}")
            return False
    
    # ADDED: View prediction history
    def view_history(self):
        """Display prediction history from database"""
        if not hasattr(self, 'conn'):
            messagebox.showerror("Error", "Database not initialized")
            return
        
        # Create new window
        history_win = tk.Toplevel(self.root)
        history_win.title("Prediction History")
        history_win.geometry("800x500")
        history_win.configure(bg='#f0f0f0')
        
        # Create Treeview for displaying history
        columns = ('ID', 'Stock', 'Model', 'Date', 'Current Price', 'Predicted Price', 'Change', 'Recommendation', 'Timestamp')
        tree = ttk.Treeview(history_win, columns=columns, show='headings', height=15)
        
        # Define headings
        headings = ['ID', 'Stock', 'Model', 'Prediction For', 'Current Price', 'Predicted Price', 'Change', 'Recommendation', 'Made On']
        for col, heading in zip(columns, headings):
            tree.heading(col, text=heading)
            tree.column(col, width=100)
        
        # Adjust column widths
        tree.column('ID', width=50)
        tree.column('Stock', width=80)
        tree.column('Model', width=100)
        tree.column('Date', width=100)
        tree.column('Current Price', width=100)
        tree.column('Predicted Price', width=100)
        tree.column('Change', width=80)
        tree.column('Recommendation', width=100)
        tree.column('Timestamp', width=150)
        
        # Add scrollbar
        scrollbar = ttk.Scrollbar(history_win, orient='vertical', command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        
        tree.pack(side='left', fill='both', expand=True, padx=10, pady=10)
        scrollbar.pack(side='right', fill='y', padx=(0, 10), pady=10)
        
        try:
            # Fetch all predictions
            self.cursor.execute('''
                SELECT id, stock_symbol, model_type, prediction_date, 
                       current_price, predicted_price, percentage_change, 
                       recommendation, timestamp
                FROM predictions
                ORDER BY timestamp DESC
                LIMIT 50
            ''')
            
            for row in self.cursor.fetchall():
                # Format change with +/-
                change_str = f"{row[6]:+.2f}%"
                # Format prices
                current_price_str = f"${row[4]:.2f}"
                predicted_price_str = f"${row[5]:.2f}"
                
                tree.insert('', 'end', values=(
                    row[0], row[1], row[2], row[3], 
                    current_price_str, predicted_price_str, change_str, 
                    row[7], row[8][:16]
                ))
            
            if not tree.get_children():
                # Insert a message if no records
                tree.insert('', 'end', values=('No predictions found', '', '', '', '', '', '', '', ''))
                
            # Add double-click to show details
            def on_double_click(event):
                selection = tree.selection()
                if selection:
                    item = tree.item(selection[0])
                    values = item['values']
                    if values[0] != 'No predictions found':
                        self.show_prediction_details(values)
            
            tree.bind('<Double-Button-1>', on_double_click)
            
        except Exception as e:
            messagebox.showerror("Database Error", f"Failed to load history: {e}")
    
    # ADDED: Show prediction details
    def show_prediction_details(self, values):
        """Show detailed prediction information"""
        detail_win = tk.Toplevel()
        detail_win.title(f"Prediction Details - ID: {values[0]}")
        detail_win.geometry("800x580")
        #pred_window.geometry("400x380")
        detail_win.configure(bg='white')
        
        # Display details
        details = f"""
        {'='*35}
        PREDICTION DETAILS
        {'='*35}
        
        Stock: {values[1]}
        Model: {values[2]}
        Prediction Date: {values[3]}
        
        {'-'*35}
        
        Current Price: {values[4]}
        Predicted Price: {values[5]}
        Expected Change: {values[6]}
        
        Recommendation: {values[7]}
        
        {'-'*35}
        
        Prediction Made: {values[8]}
        """
        
        text_area = tk.Text(detail_win, wrap=tk.WORD, font=('Courier', 11), 
                           bg='white', padx=20, pady=20)
        text_area.pack(fill='both', expand=True)
        text_area.insert('1.0', details)
        text_area.config(state='disabled')
        
        tk.Button(detail_win, text="Close", command=detail_win.destroy,
                 bg='#34495e', fg='white', width=15, height=2).pack(pady=10)
    
    # ADDED: Clear prediction history
    def clear_history(self):
        """Clear all prediction history"""
        if messagebox.askyesno("Confirm", "Are you sure you want to clear all prediction history?"):
            try:
                self.cursor.execute('DELETE FROM predictions')
                self.conn.commit()
                messagebox.showinfo("Success", "History cleared successfully!")
                self.status_text.set("Prediction history cleared")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to clear history: {e}")
    
    # ADDED: Cleanup on closing
    def on_closing(self):
        """Handle application closing"""
        try:
            self.conn.close()
            print("Database connection closed")
        except:
            pass
        self.root.destroy()
    
    def setup_dashboard(self):
    
        # Create main container with scrollbar
        main_canvas = tk.Canvas(self.root, bg='#f0f0f0')
        main_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Add scrollbar
        scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=main_canvas.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        main_canvas.configure(yscrollcommand=scrollbar.set)
        
        # Create scrollable frame
        scrollable_frame = tk.Frame(main_canvas, bg='#f0f0f0')
        main_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        
        # Configure scrolling
        scrollable_frame.bind(
            "<Configure>",
            lambda e: main_canvas.configure(scrollregion=main_canvas.bbox("all"))
        )
    
        # Bind mouse wheel for scrolling
        def on_mousewheel(event):
            main_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        
        main_canvas.bind_all("<MouseWheel>", on_mousewheel)
        
        # Top frame - Header
        header_frame = tk.Frame(scrollable_frame, bg='#2c3e50', height=60)
        header_frame.pack(fill=tk.X)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(header_frame, text="📈 Stock Price Prediction Dashboard", 
                               font=('Arial', 18, 'bold'), bg='#2c3e50', fg='white')
        title_label.pack(pady=15)
        
        # Main content frame
        content_frame = tk.Frame(scrollable_frame, bg='#f0f0f0')
        content_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Controls
        self.create_control_panel(content_frame)
        
        # Right panel - Charts
        self.create_chart_panel(content_frame)
        
        # Bottom frame - Status
        status_frame = tk.Frame(scrollable_frame, bg='#34495e', height=30)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        status_frame.pack_propagate(False)
        
        status_label = tk.Label(status_frame, textvariable=self.status_text, 
                               bg='#34495e', fg='white', font=('Arial', 10))
        status_label.pack(side=tk.LEFT, padx=10, pady=5)
    
    def create_control_panel(self, parent):
        """Create control panel with inputs"""
        
        self.control_frame = tk.Frame(parent, bg='white', relief=tk.RAISED, bd=2)
        self.control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        
        # Title
        tk.Label(self.control_frame, text="⚙️ Controls", font=('Arial', 14, 'bold'),
                bg='white', fg='#2c3e50').pack(pady=10)
        
        # Stock selection
        self.create_input_section("Stock Selection")
        
        tk.Label(self.control_frame, text="Select Stock:", bg='white').pack(anchor=tk.W, padx=20, pady=2)
        
        self.stock_combo = ttk.Combobox(self.control_frame, textvariable=self.stock_symbol, 
                                   width=20, state='readonly')
        self.stock_combo.pack(anchor=tk.W, padx=20, pady=2)
        self.stock_combo.bind('<<ComboboxSelected>>', self.load_selected_stock)
        
        tk.Button(self.control_frame, text="📂 Browse Files", command=self.load_file,
                 bg='#3498db', fg='white', width=20).pack(pady=5)
        
        # Data info
        self.data_info = tk.Label(self.control_frame, text="No data loaded", 
                                  bg='white', fg='red', font=('Arial', 9))
        self.data_info.pack(pady=5)
        
        # Model parameters
        self.create_input_section("Model Parameters")
        
        tk.Label(self.control_frame, text="Model Type:", bg='white').pack(anchor=tk.W, padx=20, pady=2)
        model_combo = ttk.Combobox(self.control_frame, textvariable=self.model_type,
                                   values=list(self.models.keys()), width=20, state='readonly')
        model_combo.pack(anchor=tk.W, padx=20, pady=2)
        
        tk.Label(self.control_frame, text="Test Size (%):", bg='white').pack(anchor=tk.W, padx=20, pady=2)
        test_scale = tk.Scale(self.control_frame, from_=10, to=40, orient=tk.HORIZONTAL,
                                 length=150, bg='white', variable=self.test_size_value)
        test_scale.pack(anchor=tk.W, padx=20, pady=2)
        
        tk.Label(self.control_frame, text="Prediction Days:", bg='white').pack(anchor=tk.W, padx=20, pady=2)
        pred_spin = tk.Spinbox(self.control_frame, from_=1, to=30, width=10, 
                               textvariable=self.pred_days_value)
        pred_spin.pack(anchor=tk.W, padx=20, pady=2)
        
        # Action buttons
        self.create_input_section("Actions")
        
        tk.Button(self.control_frame, text="🔧 Train Model", command=self.train_model,
                 bg='#27ae60', fg='white', width=20, height=2).pack(pady=5)
        
        tk.Button(self.control_frame, text="🎯 Make Prediction", command=self.predict,
                 bg='#e67e22', fg='white', width=20, height=2).pack(pady=5)
        
        # ADDED: Database buttons section
        self.create_input_section("Database")
        
        tk.Button(self.control_frame, text="📊 View History", command=self.view_history,
                 bg='#9b59b6', fg='white', width=20, height=1).pack(pady=5)
        
        tk.Button(self.control_frame, text="🗑️ Clear History", command=self.clear_history,
                 bg='#e74c3c', fg='white', width=20, height=1).pack(pady=5)
        
        # Metrics display
        self.create_input_section("Model Metrics")
        
        self.metrics_frame = tk.Frame(self.control_frame, bg='white', height=150)
        self.metrics_frame.pack(fill=tk.X, padx=20, pady=5)
        
        self.metrics_text = tk.Text(self.metrics_frame, height=8, width=25, 
                                   font=('Courier', 9), bg='#f9f9f9')
        self.metrics_text.pack(fill=tk.BOTH, expand=True)
        
        # Initial metrics message
        self.metrics_text.insert('1.0', "No model trained yet\n\nTrain a model to see metrics")
        self.metrics_text.config(state=tk.DISABLED)
    
    def create_input_section(self, title):
        """Create a section header"""
        separator = tk.Frame(self.control_frame, bg='#bdc3c7', height=1)
        separator.pack(fill=tk.X, padx=10, pady=10)
        
        label = tk.Label(self.control_frame, text=title, font=('Arial', 11, 'bold'),
                        bg='white', fg='#2c3e50')
        label.pack()
    
    def create_chart_panel(self, parent):
        """Create chart panel with multiple plots"""
        
        chart_frame = tk.Frame(parent, bg='white', relief=tk.RAISED, bd=2)
        chart_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Title
        tk.Label(chart_frame, text="📊 Visualization", font=('Arial', 14, 'bold'),
                bg='white', fg='#2c3e50').pack(pady=5)
        
        # Create matplotlib figure
        self.fig = Figure(figsize=(10, 8))
        
        # Create subplots
        self.ax1 = self.fig.add_subplot(211)  # Historical data
        self.ax2 = self.fig.add_subplot(212)  # Predictions
        
        # Configure plots
        self.ax1.set_title('Historical Stock Prices', fontsize=12, fontweight='bold')
        self.ax1.set_xlabel('Date')
        self.ax1.set_ylabel('Price ($)')
        self.ax1.grid(True, alpha=0.3)
        
        self.ax2.set_title('Model Performance', fontsize=12, fontweight='bold')
        self.ax2.set_xlabel('Actual Price ($)')
        self.ax2.set_ylabel('Predicted Price ($)')
        self.ax2.grid(True, alpha=0.3)
        
        self.fig.tight_layout(pad=3.0)
        
        # Embed in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    def load_available_stocks(self):
        """Load available stock files"""
        self.stock_files = []
        if os.path.exists('stock_data'):
            for file in os.listdir('stock_data'):
                if file.endswith('.csv'):
                    stock_name = file.replace('.csv', '')
                    self.stock_files.append(stock_name)
            
            if self.stock_files:
                self.stock_combo['values'] = self.stock_files
                self.stock_symbol.set(self.stock_files[0])
    
    def load_file(self):
        """Load stock file"""
        filename = filedialog.askopenfilename(
            title="Select Stock Data File",
            initialdir='stock_data',
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if filename:
            self.load_stock_data(filename)
            # Update combobox
            stock_name = os.path.basename(filename).replace('.csv', '')
            if stock_name not in self.stock_files:
                self.stock_files.append(stock_name)
                self.stock_combo['values'] = self.stock_files
            self.stock_symbol.set(stock_name)
    
    def load_selected_stock(self, event):
        """Load selected stock from combobox"""
        filename = f"stock_data/{self.stock_symbol.get()}.csv"
        if os.path.exists(filename):
            self.load_stock_data(filename)
    
    def load_stock_data(self, filename):
        """Load and process stock data"""
        try:
            self.status_text.set(f"Loading {os.path.basename(filename)}...")
            self.root.update()
            
            # Load data
            df = pd.read_csv(filename)
            
            # Find date column
            date_col = None
            for col in df.columns:
                if 'date' in col.lower():
                    date_col = col
                    break
            
            # Find price column
            price_col = None
            for col in df.columns:
                if 'close' in col.lower() or 'price' in col.lower():
                    price_col = col
                    break
            
            if not price_col:
                # Use first numeric column
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    price_col = numeric_cols[0]
                else:
                    messagebox.showerror("Error", "No price column found")
                    return
            
            # Convert date if found
            if date_col:
                df[date_col] = pd.to_datetime(df[date_col])
                df.set_index(date_col, inplace=True)
            
            # Store data
            self.data = df[[price_col]].copy()
            self.data.columns = ['Close']
            self.data = self.data.sort_index()
            
            # Update info
            date_range = f"{self.data.index[0].date()} to {self.data.index[-1].date()}" if hasattr(self.data.index[0], 'date') else "Date range available"
            
            self.data_info.config(text=f"✓ Loaded: {len(self.data)} days\n"
                                       f"📅 Range: {date_range}\n"
                                       f"💰 Price: ${self.data['Close'].min():.2f} - ${self.data['Close'].max():.2f}",
                                 fg='green')
            
            # Plot historical data
            self.plot_historical()
            
            self.status_text.set(f"Loaded {len(self.data)} records for {self.stock_symbol.get()}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load data: {str(e)}")
            self.status_text.set("Error loading data")
    
    def plot_historical(self):
        """Plot historical stock data"""
        self.ax1.clear()
        
        # Plot price
        self.data['Close'].plot(ax=self.ax1, color='#3498db', linewidth=2)
        
        # Add moving averages
        if len(self.data) > 20:
            ma20 = self.data['Close'].rolling(20).mean()
            ma50 = self.data['Close'].rolling(50).mean()
            ma20.plot(ax=self.ax1, color='#e67e22', linewidth=1.5, linestyle='--', label='MA20')
            ma50.plot(ax=self.ax1, color='#27ae60', linewidth=1.5, linestyle='--', label='MA50')
            self.ax1.legend()
        
        self.ax1.set_title(f'{self.stock_symbol.get()} - Historical Prices')
        self.ax1.set_xlabel('Date')
        self.ax1.set_ylabel('Price ($)')
        self.ax1.grid(True, alpha=0.3)
        
        self.canvas.draw()
    
    def prepare_data(self):
        """Prepare data for training"""
        
        # Create features
        df = self.data.copy()
        
        # Create lag features
        for i in range(1, 11):  # Use 10 days of lags
            df[f'Lag_{i}'] = df['Close'].shift(i)
        
        # Create moving averages
        df['MA5'] = df['Close'].rolling(5).mean()
        df['MA10'] = df['Close'].rolling(10).mean()
        df['MA20'] = df['Close'].rolling(20).mean()
        
        # Drop NaN values
        df = df.dropna()
        
        # Features and target
        feature_cols = [f'Lag_{i}' for i in range(1, 11)] + ['MA5', 'MA10', 'MA20']
        X = df[feature_cols].values
        y = df['Close'].values
        
        return X, y
    
    def train_model(self):
        """Train the selected model"""
        
        if self.data is None:
            messagebox.showerror("Error", "Please load stock data first")
            return
        
        try:
            self.status_text.set("Training model...")
            self.root.update()
            
            # Prepare data
            X, y = self.prepare_data()
            
            # Split data
            test_size = self.test_size_value.get() / 100
            split_idx = int(len(X) * (1 - test_size))
            
            X_train = X[:split_idx]
            X_test = X[split_idx:]
            y_train = y[:split_idx]
            y_test = y[split_idx:]
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Store for later use
            self.X_train = X_train
            self.X_test = X_test
            self.y_train = y_train
            self.y_test = y_test
            self.X_train_scaled = X_train_scaled
            self.X_test_scaled = X_test_scaled
            
            # Train model
            model = self.models[self.model_type.get()]
            model.fit(X_train_scaled, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test_scaled)
            
            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)
            
            # Store model and predictions
            self.model = model
            self.y_pred = y_pred
            
            # Update metrics display
            self.metrics_text.config(state=tk.NORMAL)
            self.metrics_text.delete('1.0', tk.END)
            
            metrics_str = f"""
{'='*25}
MODEL METRICS
{'='*25}

Model: {self.model_type.get()}
Training: {len(X_train)} samples
Testing: {len(X_test)} samples

R² Score: {r2:.4f}
RMSE: ${rmse:.2f}
Accuracy: {r2*100:.1f}%

{'='*25}
"""
            self.metrics_text.insert('1.0', metrics_str)
            self.metrics_text.config(state=tk.DISABLED)
            
            # Plot results
            self.plot_results(y_pred)
            
            self.status_text.set(f"Model trained - R²: {r2:.3f}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Training failed: {str(e)}")
            self.status_text.set("Error training model")
    
    def plot_results(self, y_pred):
        """Plot model results"""
        self.ax2.clear()
        
        # Scatter plot
        self.ax2.scatter(self.y_test, y_pred, alpha=0.6, c='#3498db', edgecolors='white')
        
        # Perfect prediction line
        min_val = min(self.y_test.min(), y_pred.min())
        max_val = max(self.y_test.max(), y_pred.max())
        self.ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        self.ax2.set_xlabel('Actual Price ($)')
        self.ax2.set_ylabel('Predicted Price ($)')
        self.ax2.set_title(f'{self.model_type.get()} - Actual vs Predicted')
        self.ax2.legend()
        self.ax2.grid(True, alpha=0.3)
        
        self.canvas.draw()
    
    def predict(self):
        """Make next day prediction"""
        
        if self.model is None:
            messagebox.showerror("Error", "Please train a model first")
            return
        
        try:
            self.status_text.set("Making prediction...")
            self.root.update()
            
            # Get last 10 days of data
            last_values = self.data['Close'].tail(10).values
            
            # Calculate moving averages
            ma5 = self.data['Close'].tail(5).mean()
            ma10 = self.data['Close'].tail(10).mean()
            ma20 = self.data['Close'].tail(20).mean()
            
            # Prepare features
            features = np.append(last_values, [ma5, ma10, ma20])
            features = features.reshape(1, -1)
            features_scaled = self.scaler.transform(features)
            
            # Make prediction
            next_price = self.model.predict(features_scaled)[0]
            last_price = self.data['Close'].iloc[-1]
            
            # Calculate change
            change = ((next_price - last_price) / last_price) * 100
            
            # Generate recommendation
            if change > 2:
                recommendation = "STRONG BUY"
            elif change > 0:
                recommendation = "BUY"
            elif change > -2:
                recommendation = "HOLD"
            else:
                recommendation = "SELL"
            
            # ADDED: Save prediction to database
            self.save_prediction(
                self.stock_symbol.get(),
                self.model_type.get(),
                last_price,
                next_price,
                change,
                recommendation
            )
            
            # Show prediction in new window
            self.show_prediction_window(last_price, next_price, change, recommendation)
            
            self.status_text.set(f"Prediction: ${next_price:.2f} ({change:+.2f}%) - Saved to database")
            
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {str(e)}")
            self.status_text.set("Error making prediction")
    
    def show_prediction_window(self, last_price, next_price, change, recommendation):
        """Show prediction in a popup window"""
        
        pred_window = tk.Toplevel(self.root)
        pred_window.title("Prediction Result")
        pred_window.geometry("400x380")
        pred_window.configure(bg='white')
        
        # Center the window
        pred_window.transient(self.root)
        pred_window.grab_set()
        
        # Title
        tk.Label(pred_window, text="🎯 Price Prediction Result", 
                font=('Arial', 16, 'bold'), bg='white', fg='#2c3e50').pack(pady=20)
        
        # Stock info
        tk.Label(pred_window, text=f"Stock: {self.stock_symbol.get()}", 
                font=('Arial', 12), bg='white', fg='#34495e').pack()
        
        tk.Label(pred_window, text=f"Model: {self.model_type.get()}", 
                font=('Arial', 10), bg='white', fg='#7f8c8d').pack(pady=5)
        
        # ADDED: Database saved indicator
        tk.Label(pred_window, text="✓ Saved to Database", 
                font=('Arial', 9), bg='white', fg='#27ae60').pack()
        
        # Separator
        tk.Frame(pred_window, bg='#bdc3c7', height=1).pack(fill=tk.X, padx=50, pady=15)
        
        # Current price
        current_frame = tk.Frame(pred_window, bg='white')
        current_frame.pack(pady=5)
        
        tk.Label(current_frame, text="Current Price:", font=('Arial', 12),
                bg='white').pack(side=tk.LEFT, padx=5)
        tk.Label(current_frame, text=f"${last_price:.2f}", font=('Arial', 14, 'bold'),
                bg='white', fg='#3498db').pack(side=tk.LEFT)
        
        # Predicted price
        pred_frame = tk.Frame(pred_window, bg='white')
        pred_frame.pack(pady=5)
        
        tk.Label(pred_frame, text="Predicted Price:", font=('Arial', 12),
                bg='white').pack(side=tk.LEFT, padx=5)
        tk.Label(pred_frame, text=f"${next_price:.2f}", font=('Arial', 14, 'bold'),
                bg='white', fg='#27ae60').pack(side=tk.LEFT)
        
        # Change
        change_frame = tk.Frame(pred_window, bg='white')
        change_frame.pack(pady=10)
        
        tk.Label(change_frame, text="Expected Change:", font=('Arial', 12),
                bg='white').pack(side=tk.LEFT, padx=5)
        
        change_color = '#27ae60' if change > 0 else '#e74c3c'
        tk.Label(change_frame, text=f"{change:+.2f}%", font=('Arial', 14, 'bold'),
                bg='white', fg=change_color).pack(side=tk.LEFT)
        
        # Recommendation
        rec_frame = tk.Frame(pred_window, bg='white')
        rec_frame.pack(pady=20)
        
        rec_color = {
            'STRONG BUY': '#27ae60',
            'BUY': '#3498db',
            'HOLD': '#f39c12',
            'SELL': '#e74c3c'
        }.get(recommendation, '#34495e')
        
        tk.Label(rec_frame, text=recommendation, font=('Arial', 16, 'bold'),
                bg='white', fg=rec_color).pack()
        
        # Close button
        tk.Button(pred_window, text="Close", command=pred_window.destroy,
                 bg='#34495e', fg='white', width=15, height=2).pack(pady=20)

def main():
    root = tk.Tk()
    
    # Get screen dimensions
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    
    # Set window to 90% of screen size
    window_width = int(screen_width * 0.9)
    window_height = int(screen_height * 0.9)
    
    # Center the window
    x = (screen_width - window_width) // 2
    y = (screen_height - window_height) // 2
    
    root.geometry(f"{window_width}x{window_height}+{x}+{y}")
    root.configure(bg='#f0f0f0')
    
    # Make resizable
    root.resizable(True, True)
    
    app = StockDashboard(root)
    root.mainloop()

if __name__ == "__main__":
    main()
