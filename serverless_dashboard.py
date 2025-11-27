import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Page configuration
st.set_page_config(page_title="Serverless Cost Optimization Dashboard", layout="wide")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('Serverless_Data.csv')
    return df

df = load_data()

# Title
st.title("🚀 Serverless Cost Optimization Dashboard")
st.markdown("---")

# Sidebar for navigation
st.sidebar.title("Navigation")
exercise = st.sidebar.radio(
    "Select Exercise:",
    ["Overview", "Exercise 1: Top Cost Contributors", "Exercise 2: Memory Right-Sizing",
     "Exercise 3: Provisioned Concurrency", "Exercise 4: Unused Workloads",
     "Exercise 5: Cost Forecasting", "Exercise 6: Containerization Candidates"]
)

# Overview Section
if exercise == "Overview":
    st.header("📊 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Functions", len(df))
    with col2:
        st.metric("Total Monthly Cost", f"${df['CostUSD'].sum():,.2f}")
    with col3:
        st.metric("Total Invocations", f"{df['InvocationsPerMonth'].sum():,}")
    with col4:
        st.metric("Avg Cost per Function", f"${df['CostUSD'].mean():,.2f}")

    st.subheader("Data Sample")
    st.dataframe(df.head(10), width='stretch')

    # Environment breakdown
    st.subheader("Cost by Environment")
    env_costs = df.groupby('Environment')['CostUSD'].sum().reset_index()
    fig = px.pie(env_costs, values='CostUSD', names='Environment',
                 title='Cost Distribution by Environment')
    st.plotly_chart(fig, width='stretch')

# Exercise 1: Top Cost Contributors
elif exercise == "Exercise 1: Top Cost Contributors":
    st.header("💰 Exercise 1: Top Cost Contributors (80/20 Rule)")

    # Sort by cost and calculate cumulative percentage
    df_sorted = df.sort_values('CostUSD', ascending=False).reset_index(drop=True)
    df_sorted['CumulativeCost'] = df_sorted['CostUSD'].cumsum()
    total_cost = df_sorted['CostUSD'].sum()
    df_sorted['CumulativePercent'] = (df_sorted['CumulativeCost'] / total_cost) * 100

    # Find functions contributing to 80% of cost
    threshold_80 = df_sorted[df_sorted['CumulativePercent'] <= 80]
    num_functions_80 = len(threshold_80)

    st.subheader("Key Findings")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Functions for 80% Cost", f"{num_functions_80} ({num_functions_80/len(df)*100:.1f}%)")
    with col2:
        st.metric("Cost of Top 80%", f"${threshold_80['CostUSD'].sum():,.2f}")
    with col3:
        st.metric("Remaining 20% Cost", f"${(total_cost - threshold_80['CostUSD'].sum()):,.2f}")

    # Display top contributors
    st.subheader(f"Top {num_functions_80} Functions Contributing 80% of Total Cost")
    display_cols = ['FunctionName', 'Environment', 'CostUSD', 'InvocationsPerMonth', 'CumulativePercent']
    st.dataframe(threshold_80[display_cols], width='stretch')

    # Pareto chart
    st.subheader("Pareto Chart: Cost Distribution")
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(x=df_sorted.head(20)['FunctionName'], y=df_sorted.head(20)['CostUSD'],
               name="Cost (USD)", marker_color='steelblue'),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(x=df_sorted.head(20)['FunctionName'], y=df_sorted.head(20)['CumulativePercent'],
                   name="Cumulative %", marker_color='red', mode='lines+markers'),
        secondary_y=True,
    )

    fig.add_hline(y=80, line_dash="dash", line_color="green", secondary_y=True,
                  annotation_text="80% Threshold")

    fig.update_xaxes(title_text="Function Name", tickangle=-45)
    fig.update_yaxes(title_text="Cost (USD)", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative %", secondary_y=True)
    fig.update_layout(title_text="Top 20 Functions - Pareto Analysis", height=600)

    st.plotly_chart(fig, width='stretch')

    # Cost vs Invocation Frequency
    st.subheader("Cost vs Invocation Frequency")
    fig2 = px.scatter(df, x='InvocationsPerMonth', y='CostUSD',
                      hover_data=['FunctionName', 'Environment'],
                      color='Environment',
                      size='MemoryMB',
                      title='Cost vs Invocation Frequency (size = memory)',
                      labels={'InvocationsPerMonth': 'Invocations per Month', 'CostUSD': 'Cost (USD)'})
    fig2.update_xaxes(type="log")
    st.plotly_chart(fig2, width='stretch')

# Exercise 2: Memory Right-Sizing
elif exercise == "Exercise 2: Memory Right-Sizing":
    st.header("🔧 Exercise 2: Memory Right-Sizing Opportunities")

    # Calculate efficiency metric (low duration but high memory)
    df['EfficiencyScore'] = df['MemoryMB'] / (df['AvgDurationMs'] / 1000)  # MB per second

    # Identify over-provisioned functions (high memory, low duration)
    # Functions with >512MB but <500ms duration
    over_provisioned = df[(df['MemoryMB'] >= 512) & (df['AvgDurationMs'] < 500)].copy()
    over_provisioned = over_provisioned.sort_values('CostUSD', ascending=False)

    st.subheader("Key Findings")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Over-Provisioned Functions", len(over_provisioned))
    with col2:
        st.metric("Potential Monthly Savings", f"${over_provisioned['CostUSD'].sum() * 0.3:,.2f}*")

    st.caption("*Estimated 30% cost reduction by right-sizing memory")

    # Show over-provisioned functions
    st.subheader("Over-Provisioned Functions (High Memory, Low Duration)")
    if len(over_provisioned) > 0:
        # Calculate potential new memory and cost
        over_provisioned['SuggestedMemoryMB'] = (over_provisioned['MemoryMB'] * 0.5).astype(int)
        over_provisioned['EstimatedNewCost'] = over_provisioned['CostUSD'] * 0.7
        over_provisioned['PotentialSavings'] = over_provisioned['CostUSD'] - over_provisioned['EstimatedNewCost']

        display_cols = ['FunctionName', 'Environment', 'AvgDurationMs', 'MemoryMB',
                       'SuggestedMemoryMB', 'CostUSD', 'EstimatedNewCost', 'PotentialSavings']
        st.dataframe(over_provisioned[display_cols], width='stretch')

        # Visualization
        st.subheader("Memory vs Duration Analysis")
        fig = px.scatter(df, x='AvgDurationMs', y='MemoryMB',
                        color='CostUSD',
                        size='InvocationsPerMonth',
                        hover_data=['FunctionName', 'Environment'],
                        title='Memory Allocation vs Average Duration (size = invocations, color = cost)',
                        labels={'AvgDurationMs': 'Avg Duration (ms)', 'MemoryMB': 'Memory (MB)'})

        # Add reference boxes
        fig.add_shape(type="rect", x0=0, y0=512, x1=500, y1=df['MemoryMB'].max(),
                     fillcolor="red", opacity=0.1, line_width=0)
        fig.add_annotation(x=250, y=2000, text="Over-Provisioned Zone",
                          showarrow=False, font=dict(color="red", size=12))

        st.plotly_chart(fig, width='stretch')

        # Impact simulation
        st.subheader("Cost Impact Simulation")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Current Total Cost", f"${over_provisioned['CostUSD'].sum():,.2f}")
        with col2:
            st.metric("Projected Cost After Optimization", f"${over_provisioned['EstimatedNewCost'].sum():,.2f}")
        with col3:
            st.metric("Total Savings", f"${over_provisioned['PotentialSavings'].sum():,.2f}")
    else:
        st.info("No over-provisioned functions found with current criteria.")

# Exercise 3: Provisioned Concurrency Optimization
elif exercise == "Exercise 3: Provisioned Concurrency":
    st.header("⚡ Exercise 3: Provisioned Concurrency Optimization")

    # Filter functions with provisioned concurrency
    pc_functions = df[df['ProvisionedConcurrency'] > 0].copy()

    st.subheader("Key Findings")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Functions with PC", len(pc_functions))
    with col2:
        st.metric("Total PC Units", int(pc_functions['ProvisionedConcurrency'].sum()))
    with col3:
        avg_cold_start = pc_functions['ColdStartRate'].mean()
        st.metric("Avg Cold Start Rate", f"{avg_cold_start:.2%}")

    # Analysis
    st.subheader("Provisioned Concurrency Analysis")

    if len(pc_functions) > 0:
        # Estimate PC cost (roughly 40% of total cost for PC functions)
        pc_functions['EstimatedPCCost'] = pc_functions['CostUSD'] * 0.4
        pc_functions['CostPerPCUnit'] = pc_functions['EstimatedPCCost'] / pc_functions['ProvisionedConcurrency']

        # Recommendation: Remove PC if cold start rate is already very low
        pc_functions['Recommendation'] = pc_functions.apply(
            lambda row: 'Remove PC' if row['ColdStartRate'] <= 0.01 else
                       ('Reduce PC' if row['ColdStartRate'] <= 0.03 else 'Keep PC'),
            axis=1
        )

        display_cols = ['FunctionName', 'Environment', 'ProvisionedConcurrency',
                       'ColdStartRate', 'CostUSD', 'EstimatedPCCost', 'Recommendation']
        st.dataframe(pc_functions[display_cols], width='stretch')

        # Visualization
        st.subheader("Cold Start Rate vs PC Cost")
        fig = px.scatter(pc_functions, x='ColdStartRate', y='EstimatedPCCost',
                        size='ProvisionedConcurrency',
                        color='Recommendation',
                        hover_data=['FunctionName', 'Environment'],
                        title='Cold Start Rate vs Provisioned Concurrency Cost',
                        labels={'ColdStartRate': 'Cold Start Rate', 'EstimatedPCCost': 'Estimated PC Cost (USD)'})

        fig.add_vline(x=0.01, line_dash="dash", line_color="green",
                     annotation_text="1% Cold Start Threshold")
        fig.add_vline(x=0.03, line_dash="dash", line_color="orange",
                     annotation_text="3% Cold Start Threshold")

        st.plotly_chart(fig, width='stretch')

        # Recommendations summary
        st.subheader("Optimization Recommendations")
        recommendations = pc_functions['Recommendation'].value_counts()

        col1, col2, col3 = st.columns(3)
        with col1:
            remove_count = recommendations.get('Remove PC', 0)
            remove_savings = pc_functions[pc_functions['Recommendation'] == 'Remove PC']['EstimatedPCCost'].sum()
            st.metric("Remove PC", f"{remove_count} functions", f"Save ${remove_savings:,.2f}")
        with col2:
            reduce_count = recommendations.get('Reduce PC', 0)
            reduce_savings = pc_functions[pc_functions['Recommendation'] == 'Reduce PC']['EstimatedPCCost'].sum() * 0.5
            st.metric("Reduce PC", f"{reduce_count} functions", f"Save ${reduce_savings:,.2f}")
        with col3:
            keep_count = recommendations.get('Keep PC', 0)
            st.metric("Keep PC", f"{keep_count} functions")
    else:
        st.info("No functions with provisioned concurrency found.")

# Exercise 4: Unused or Low-Value Workloads
elif exercise == "Exercise 4: Unused Workloads":
    st.header("🔍 Exercise 4: Unused or Low-Value Workloads")

    # Calculate percentage of total invocations
    total_invocations = df['InvocationsPerMonth'].sum()
    df['InvocationPercent'] = (df['InvocationsPerMonth'] / total_invocations) * 100

    # Find low-value workloads: <1% invocations but high cost (>$10)
    low_value = df[(df['InvocationPercent'] < 1) & (df['CostUSD'] > 10)].copy()
    low_value = low_value.sort_values('CostUSD', ascending=False)

    st.subheader("Key Findings")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Low-Value Functions", len(low_value))
    with col2:
        st.metric("Cost of Low-Value Functions", f"${low_value['CostUSD'].sum():,.2f}")
    with col3:
        pct_of_total = (low_value['CostUSD'].sum() / df['CostUSD'].sum()) * 100
        st.metric("% of Total Cost", f"{pct_of_total:.1f}%")

    st.subheader("Low-Value Workloads (<1% of invocations, >$10 cost)")
    if len(low_value) > 0:
        low_value['CostPerInvocation'] = low_value['CostUSD'] / low_value['InvocationsPerMonth']

        display_cols = ['FunctionName', 'Environment', 'InvocationsPerMonth',
                       'InvocationPercent', 'CostUSD', 'CostPerInvocation']
        st.dataframe(low_value[display_cols], width='stretch')

        # Visualization
        st.subheader("Invocation % vs Cost Analysis")
        fig = px.scatter(df, x='InvocationPercent', y='CostUSD',
                        hover_data=['FunctionName', 'Environment'],
                        color='Environment',
                        title='Invocation Percentage vs Cost',
                        labels={'InvocationPercent': 'Invocation % of Total', 'CostUSD': 'Cost (USD)'})

        # Highlight low-value zone
        fig.add_shape(type="rect", x0=0, y0=10, x1=1, y1=df['CostUSD'].max(),
                     fillcolor="red", opacity=0.1, line_width=0)
        fig.add_annotation(x=0.5, y=df['CostUSD'].max() * 0.9, text="Low-Value Zone",
                          showarrow=False, font=dict(color="red", size=12))

        st.plotly_chart(fig, width='stretch')

        # Cost per invocation analysis
        st.subheader("Cost per Invocation (Top 10 Most Expensive)")
        df['CostPerInvocation'] = df['CostUSD'] / df['InvocationsPerMonth']
        top_expensive = df.nlargest(10, 'CostPerInvocation')

        fig2 = px.bar(top_expensive, x='FunctionName', y='CostPerInvocation',
                     color='Environment',
                     title='Top 10 Most Expensive Functions per Invocation',
                     labels={'CostPerInvocation': 'Cost per Invocation (USD)'})
        fig2.update_xaxes(tickangle=-45)
        st.plotly_chart(fig2, width='stretch')
    else:
        st.info("No low-value workloads found with current criteria.")

# Exercise 5: Cost Forecasting
elif exercise == "Exercise 5: Cost Forecasting":
    st.header("📈 Exercise 5: Cost Forecasting Model")

    st.subheader("Model: Cost ≈ Invocations × Duration × Memory × Coefficients + DataTransfer")

    # Prepare features
    X = df[['InvocationsPerMonth', 'AvgDurationMs', 'MemoryMB', 'DataTransferGB']].values
    y = df['CostUSD'].values

    # Build linear regression model
    model = LinearRegression()
    model.fit(X, y)

    # Predictions
    y_pred = model.predict(X)

    # Model performance
    r2 = r2_score(y, y_pred)
    mae = mean_absolute_error(y, y_pred)

    st.subheader("Model Performance")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("R² Score", f"{r2:.4f}")
    with col2:
        st.metric("Mean Absolute Error", f"${mae:.2f}")
    with col3:
        accuracy = (1 - mae / y.mean()) * 100
        st.metric("Accuracy", f"{accuracy:.1f}%")

    # Display coefficients
    st.subheader("Model Coefficients")
    coef_df = pd.DataFrame({
        'Feature': ['Invocations/Month', 'Avg Duration (ms)', 'Memory (MB)', 'Data Transfer (GB)'],
        'Coefficient': model.coef_,
        'Intercept': [model.intercept_, '', '', '']
    })
    st.dataframe(coef_df, width='stretch')

    # Actual vs Predicted
    st.subheader("Actual vs Predicted Cost")
    comparison_df = df.copy()
    comparison_df['PredictedCost'] = y_pred
    comparison_df['Residual'] = comparison_df['CostUSD'] - comparison_df['PredictedCost']
    comparison_df['PercentError'] = (abs(comparison_df['Residual']) / comparison_df['CostUSD']) * 100

    fig = px.scatter(comparison_df, x='CostUSD', y='PredictedCost',
                    hover_data=['FunctionName', 'Environment'],
                    color='PercentError',
                    title='Actual vs Predicted Cost',
                    labels={'CostUSD': 'Actual Cost (USD)', 'PredictedCost': 'Predicted Cost (USD)'})

    # Add perfect prediction line
    fig.add_trace(go.Scatter(x=[0, df['CostUSD'].max()], y=[0, df['CostUSD'].max()],
                            mode='lines', name='Perfect Prediction',
                            line=dict(color='red', dash='dash')))

    st.plotly_chart(fig, width='stretch')

    # Residual analysis
    st.subheader("Prediction Residuals")
    fig2 = px.histogram(comparison_df, x='Residual', nbins=30,
                       title='Distribution of Prediction Residuals',
                       labels={'Residual': 'Residual (Actual - Predicted)'})
    st.plotly_chart(fig2, width='stretch')

    # Cost forecasting tool
    st.subheader("💡 Cost Forecasting Tool")
    st.write("Use the model to predict costs for hypothetical workloads:")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        invocations = st.number_input("Invocations/Month", min_value=0, value=1000000, step=100000)
    with col2:
        duration = st.number_input("Avg Duration (ms)", min_value=0, value=100, step=10)
    with col3:
        memory = st.number_input("Memory (MB)", min_value=128, value=512, step=128)
    with col4:
        data_transfer = st.number_input("Data Transfer (GB)", min_value=0, value=50, step=10)

    # Predict
    predicted_cost = model.predict([[invocations, duration, memory, data_transfer]])[0]
    st.success(f"**Predicted Monthly Cost: ${predicted_cost:.2f}**")

# Exercise 6: Containerization Candidates
elif exercise == "Exercise 6: Containerization Candidates":
    st.header("🐳 Exercise 6: Containerization Candidates")

    st.subheader("Criteria for Containerization:")
    st.write("- Long-running (>3s duration)")
    st.write("- High memory (>2GB)")
    st.write("- Low invocation frequency")

    # Identify containerization candidates
    containerization_candidates = df[
        (df['AvgDurationMs'] > 3000) &
        (df['MemoryMB'] > 2048) &
        (df['InvocationsPerMonth'] < 500000)
    ].copy()

    containerization_candidates = containerization_candidates.sort_values('CostUSD', ascending=False)

    st.subheader("Key Findings")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Containerization Candidates", len(containerization_candidates))
    with col2:
        st.metric("Current Lambda Cost", f"${containerization_candidates['CostUSD'].sum():,.2f}")
    with col3:
        # Estimate 40% savings with containerization (Fargate/ECS)
        savings = containerization_candidates['CostUSD'].sum() * 0.4
        st.metric("Potential Savings (40%)", f"${savings:,.2f}")

    if len(containerization_candidates) > 0:
        st.subheader("Functions Suitable for Containerization")

        # Add analysis columns
        containerization_candidates['EstimatedContainerCost'] = containerization_candidates['CostUSD'] * 0.6
        containerization_candidates['PotentialSavings'] = containerization_candidates['CostUSD'] - containerization_candidates['EstimatedContainerCost']
        containerization_candidates['DurationSeconds'] = containerization_candidates['AvgDurationMs'] / 1000
        containerization_candidates['MemoryGB'] = containerization_candidates['MemoryMB'] / 1024

        display_cols = ['FunctionName', 'Environment', 'InvocationsPerMonth',
                       'DurationSeconds', 'MemoryGB', 'CostUSD',
                       'EstimatedContainerCost', 'PotentialSavings']
        st.dataframe(containerization_candidates[display_cols], width='stretch')

        # 3D Visualization
        st.subheader("Containerization Candidate Analysis")
        fig = px.scatter_3d(df, x='AvgDurationMs', y='MemoryMB', z='InvocationsPerMonth',
                           color='CostUSD',
                           size='CostUSD',
                           hover_data=['FunctionName', 'Environment'],
                           title='Duration vs Memory vs Invocations (color & size = cost)',
                           labels={'AvgDurationMs': 'Duration (ms)',
                                  'MemoryMB': 'Memory (MB)',
                                  'InvocationsPerMonth': 'Invocations/Month'})

        # Add threshold planes
        fig.add_trace(go.Mesh3d(
            x=[3000, 3000, df['AvgDurationMs'].max(), df['AvgDurationMs'].max()],
            y=[2048, df['MemoryMB'].max(), df['MemoryMB'].max(), 2048],
            z=[0, 0, 0, 0],
            opacity=0.1,
            color='red',
            name='Containerization Zone'
        ))

        st.plotly_chart(fig, width='stretch')

        # Comparison chart
        st.subheader("Lambda vs Container Cost Comparison")
        comparison_data = pd.DataFrame({
            'Function': containerization_candidates['FunctionName'],
            'Lambda Cost': containerization_candidates['CostUSD'],
            'Container Cost': containerization_candidates['EstimatedContainerCost']
        })

        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=comparison_data['Function'], y=comparison_data['Lambda Cost'],
                             name='Lambda Cost', marker_color='steelblue'))
        fig2.add_trace(go.Bar(x=comparison_data['Function'], y=comparison_data['Container Cost'],
                             name='Container Cost', marker_color='lightgreen'))

        fig2.update_layout(title='Cost Comparison: Lambda vs Containers',
                          xaxis_title='Function Name',
                          yaxis_title='Monthly Cost (USD)',
                          barmode='group')
        fig2.update_xaxes(tickangle=-45)

        st.plotly_chart(fig2, width='stretch')

        # Recommendations
        st.subheader("Migration Recommendations")
        st.info(f"""
        **High Priority Migration Candidates:**
        - {len(containerization_candidates[containerization_candidates['CostUSD'] > 50])} functions with cost >$50/month
        - Total potential savings: ${containerization_candidates['PotentialSavings'].sum():,.2f}/month
        - Consider AWS Fargate, ECS, or EKS for containerized workloads

        **Benefits of Containerization:**
        - Better cost efficiency for long-running processes
        - No cold starts
        - More control over runtime environment
        - Better suited for resource-intensive workloads
        """)
    else:
        st.info("No functions meet the containerization criteria with current thresholds.")
        st.write("Try adjusting criteria:")
        st.write("- All functions with duration >3s:", len(df[df['AvgDurationMs'] > 3000]))
        st.write("- All functions with memory >2GB:", len(df[df['MemoryMB'] > 2048]))

# Footer
st.markdown("---")
st.markdown("**Serverless Cost Optimization Dashboard** | Data Analysis & Recommendations")
