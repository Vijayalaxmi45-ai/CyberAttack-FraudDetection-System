import dash
from dash import dcc, html, Input, Output, callback
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import requests
import json
from datetime import datetime, timedelta
import dash_bootstrap_components as dbc

# Initialize the Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY])
server = app.server

# API base URL
API_BASE = "http://localhost:5000"

# Layout
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("🛡️ AI-Based Cyber Attack & Fraud Detection System", 
                   className="text-center mb-4 text-primary"),
            html.Hr()
        ])
    ]),
    
    # System Status Card
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("System Status", className="card-title"),
                    html.Div(id="system-status")
                ])
            ], color="primary", outline=True)
        ], width=12)
    ], className="mb-4"),
    
    # Statistics Cards
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Credit Card Transactions", className="card-title"),
                    html.Div(id="credit-card-stats")
                ])
            ], color="info", outline=True)
        ], width=6),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Network Connections", className="card-title"),
                    html.Div(id="network-stats")
                ])
            ], color="success", outline=True)
        ], width=6)
    ], className="mb-4"),
    
    # Real-time Detection Section
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Real-time Detection", className="card-title"),
                    dbc.Row([
                        dbc.Col([
                            html.Label("Transaction Amount:"),
                            dbc.Input(id="transaction-amount", type="number", placeholder="100.00", value=100)
                        ], width=3),
                        dbc.Col([
                            html.Label("Time (hours):"),
                            dbc.Input(id="transaction-time", type="number", placeholder="12", value=12)
                        ], width=3),
                        dbc.Col([
                            html.Button("Check Fraud", id="check-fraud-btn", color="danger", className="mt-4")
                        ], width=3),
                        dbc.Col([
                            html.Div(id="fraud-result", className="mt-4")
                        ], width=3)
                    ])
                ])
            ], color="warning", outline=True)
        ], width=12)
    ], className="mb-4"),
    
    # Model Performance Comparison
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Model Performance Comparison", className="card-title"),
                    dcc.Tabs(id="model-tabs", value="credit-card", children=[
                        dcc.Tab(label="Credit Card Fraud", value="credit-card"),
                        dcc.Tab(label="Network Attacks", value="nsl-kdd")
                    ]),
                    html.Div(id="model-performance-content")
                ])
            ])
        ], width=12)
    ], className="mb-4"),
    
    # Visualization Charts
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Fraud Distribution", className="card-title"),
                    dcc.Graph(id="fraud-distribution-chart")
                ])
            ], color="light", outline=True)
        ], width=6),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Attack Types Distribution", className="card-title"),
                    dcc.Graph(id="attack-types-chart")
                ])
            ], color="light", outline=True)
        ], width=6)
    ], className="mb-4"),
    
    # Alert System
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4("Recent Alerts", className="card-title"),
                    html.Div(id="alerts-container")
                ])
            ], color="danger", outline=True)
        ], width=12)
    ]),
    
    # Auto-refresh interval
    dcc.Interval(
        id='interval-component',
        interval=30*1000,  # 30 seconds
        n_intervals=0
    )
], fluid=True)

# Callbacks
@app.callback(
    Output('system-status', 'children'),
    Input('interval-component', 'n_intervals')
)
def update_system_status(n):
    try:
        response = requests.get(f"{API_BASE}/health")
        if response.status_code == 200:
            data = response.json()
            status_color = "success" if data['status'] == 'healthy' else "danger"
            return dbc.Alert([
                html.H5("System Healthy", className="alert-heading"),
                html.P(f"Status: {data['status']}"),
                html.P(f"Models Loaded: {data['models_loaded']}"),
                html.P(f"Last Check: {data['timestamp']}")
            ], color=status_color)
        else:
            return dbc.Alert("API Connection Failed", color="danger")
    except:
        return dbc.Alert("Unable to connect to backend", color="warning")

@app.callback(
    Output('credit-card-stats', 'children'),
    Output('network-stats', 'children'),
    Input('interval-component', 'n_intervals')
)
def update_statistics(n):
    try:
        response = requests.get(f"{API_BASE}/stats/summary")
        if response.status_code == 200:
            data = response.json()
            
            # Credit Card Stats
            cc_stats = data.get('credit_card', {})
            cc_content = [
                html.P(f"Total Transactions: {cc_stats.get('total_transactions', 'N/A'):,}"),
                html.P(f"Fraud Cases: {cc_stats.get('fraud_cases', 'N/A'):,}"),
                html.P(f"Fraud Rate: {cc_stats.get('fraud_percentage', 0):.2f}%"),
                html.P(f"Avg Amount: ${cc_stats.get('avg_amount', 0):.2f}")
            ]
            
            # Network Stats
            net_stats = data.get('nsl_kdd', {})
            net_content = [
                html.P(f"Total Connections: {net_stats.get('total_connections', 'N/A'):,}"),
                html.P(f"Attack Cases: {net_stats.get('attack_cases', 'N/A'):,}"),
                html.P(f"Attack Rate: {net_stats.get('attack_percentage', 0):.2f}%"),
                html.P(f"Unique Attack Types: {len(net_stats.get('attack_types', {}))}")
            ]
            
            return cc_content, net_content
        else:
            return [html.P("Unable to load statistics")], [html.P("Unable to load statistics")]
    except:
        return [html.P("API Error")], [html.P("API Error")]

@app.callback(
    Output('fraud-result', 'children'),
    Input('check-fraud-btn', 'n_clicks'),
    State('transaction-amount', 'value'),
    State('transaction-time', 'value')
)
def check_fraud(n_clicks, amount, time):
    if n_clicks is None or amount is None or time is None:
        return ""
    
    try:
        # Create sample transaction data
        transaction_data = {
            'transactions': [{
                'Time': time * 3600,  # Convert hours to seconds
                'Amount': amount,
                'V1': 0.0, 'V2': 0.0, 'V3': 0.0, 'V4': 0.0, 'V5': 0.0,
                'V6': 0.0, 'V7': 0.0, 'V8': 0.0, 'V9': 0.0, 'V10': 0.0,
                'V11': 0.0, 'V12': 0.0, 'V13': 0.0, 'V14': 0.0, 'V15': 0.0,
                'V16': 0.0, 'V17': 0.0, 'V18': 0.0, 'V19': 0.0, 'V20': 0.0,
                'V21': 0.0, 'V22': 0.0, 'V23': 0.0, 'V24': 0.0, 'V25': 0.0,
                'V26': 0.0, 'V27': 0.0, 'V28': 0.0
            }]
        }
        
        response = requests.post(f"{API_BASE}/predict/fraud", json=transaction_data)
        
        if response.status_code == 200:
            result = response.json()
            prediction = result['predictions'][0]
            
            if prediction['prediction'] == 1:
                return dbc.Alert([
                    html.H5("⚠️ FRAUD DETECTED!", className="alert-heading"),
                    html.P(f"Risk Level: {prediction['risk_level']}"),
                    html.P(f"Fraud Probability: {prediction['fraud_probability']:.2%}")
                ], color="danger")
            else:
                return dbc.Alert([
                    html.H5("✅ Transaction Safe", className="alert-heading"),
                    html.P(f"Risk Level: {prediction['risk_level']}"),
                    html.P(f"Fraud Probability: {prediction['fraud_probability']:.2%}")
                ], color="success")
        else:
            return dbc.Alert("Error checking fraud", color="warning")
    except:
        return dbc.Alert("API Error", color="danger")

@app.callback(
    Output('model-performance-content', 'children'),
    Input('model-tabs', 'value')
)
def update_model_performance(tab_value):
    try:
        response = requests.get(f"{API_BASE}/models/performance?dataset={tab_value}")
        if response.status_code == 200:
            data = response.json()
            
            # Create performance table
            supervised_data = data.get('supervised', [])
            unsupervised_data = data.get('unsupervised', [])
            
            supervised_df = pd.DataFrame(supervised_data)
            unsupervised_df = pd.DataFrame(unsupervised_data)
            
            content = []
            
            if not supervised_df.empty:
                content.append(html.H5("Supervised Models"))
                content.append(dbc.Table.from_dataframe(
                    supervised_df.round(4),
                    striped=True,
                    bordered=True,
                    hover=True,
                    size="sm"
                ))
            
            if not unsupervised_df.empty:
                content.append(html.H5("Unsupervised Models"))
                content.append(dbc.Table.from_dataframe(
                    unsupervised_df.round(4),
                    striped=True,
                    bordered=True,
                    hover=True,
                    size="sm"
                ))
            
            return content
        else:
            return html.P("Unable to load model performance")
    except:
        return html.P("API Error")

@app.callback(
    Output('fraud-distribution-chart', 'figure'),
    Output('attack-types-chart', 'figure'),
    Input('interval-component', 'n_intervals')
)
def update_charts(n):
    try:
        response = requests.get(f"{API_BASE}/stats/summary")
        if response.status_code == 200:
            data = response.json()
            
            # Fraud Distribution Chart
            cc_stats = data.get('credit_card', {})
            fraud_labels = ['Normal', 'Fraud']
            fraud_values = [
                cc_stats.get('total_transactions', 0) - cc_stats.get('fraud_cases', 0),
                cc_stats.get('fraud_cases', 0)
            ]
            
            fraud_fig = px.pie(
                values=fraud_values,
                names=fraud_labels,
                title="Transaction Distribution",
                color_discrete_map={'Normal': 'lightgreen', 'Fraud': 'red'}
            )
            
            # Attack Types Chart
            net_stats = data.get('nsl_kdd', {})
            attack_types = net_stats.get('attack_types', {})
            
            if attack_types:
                attack_fig = px.bar(
                    x=list(attack_types.keys()),
                    y=list(attack_types.values()),
                    title="Attack Types Distribution",
                    labels={'x': 'Attack Type', 'y': 'Count'},
                    color=list(attack_types.keys())
                )
            else:
                attack_fig = go.Figure()
                attack_fig.add_annotation(text="No attack data available", xref="paper", yref="paper")
            
            return fraud_fig, attack_fig
        else:
            empty_fig = go.Figure()
            return empty_fig, empty_fig
    except:
        empty_fig = go.Figure()
        return empty_fig, empty_fig

@app.callback(
    Output('alerts-container', 'children'),
    Input('interval-component', 'n_intervals')
)
def update_alerts(n):
    # Simulate some alerts
    alerts = [
        {
            'timestamp': datetime.now() - timedelta(minutes=5),
            'type': 'fraud',
            'severity': 'high',
            'message': 'High-value transaction flagged as potential fraud'
        },
        {
            'timestamp': datetime.now() - timedelta(minutes=15),
            'type': 'cyberattack',
            'severity': 'medium',
            'message': 'Suspicious network activity detected'
        },
        {
            'timestamp': datetime.now() - timedelta(minutes=30),
            'type': 'anomaly',
            'severity': 'low',
            'message': 'Unusual pattern in user behavior'
        }
    ]
    
    alert_elements = []
    for alert in alerts:
        color_map = {'high': 'danger', 'medium': 'warning', 'low': 'info'}
        alert_elements.append(
            dbc.Alert([
                html.H6(f"{alert['type'].upper()} - {alert['severity'].upper()}"),
                html.P(alert['message']),
                html.Small(f"Time: {alert['timestamp'].strftime('%H:%M:%S')}")
            ], color=color_map.get(alert['severity'], 'secondary'), className="mb-2")
        )
    
    return alert_elements if alert_elements else html.P("No recent alerts")

if __name__ == '__main__':
    app.run_server(debug=True, host='0.0.0.0', port=8050)
