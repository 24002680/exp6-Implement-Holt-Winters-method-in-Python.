# exp6-Implement-Holt-Winters-method-in-Python.
AIM:


The aim is to make short-term forecasts by capturing trend and seasonality in the data

Algorithm:


Smooth the current value (level)
Update estimated trend
Update estimated seasonality
Use these to predict next points

PROGRAM:

        import pandas as pd
        import matplotlib.pyplot as plt
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        from sklearn.metrics import mean_squared_error
        import numpy as np
        
        # Load dataset
        data = pd.read_csv(r"C:\Users\admin\OneDrive\Desktop\sem 3\time series\AirPassengers.csv", parse_dates=['Month'], index_col='Month')
        print(data.head())
        
        # Resample monthly start frequency to ensure date index consistency, sum for aggregation
        data_monthly = data.resample('MS').sum()
        print(data_monthly.head())
        data_monthly.plot(title='Monthly Air Passengers')
        plt.show()
        
        # Decompose to check trend, seasonal, and residual components
        from statsmodels.tsa.seasonal import seasonal_decompose
        decomposition = seasonal_decompose(data_monthly, model="additive")
        decomposition.plot()
        plt.show()
        
        # Split into train and test sets (80% train)
        train_size = int(len(data_monthly) * 0.8)
        train_data = data_monthly[:train_size]
        test_data = data_monthly[train_size:]
        
        # Build Holt-Winters Exponential Smoothing model with multiplicative seasonality (data is strictly positive)
        model_add = ExponentialSmoothing(
            train_data,
            trend='add',
            seasonal='mul',
            seasonal_periods=12
        ).fit()
        
        # Forecast for the test period
        test_predictions_add = model_add.forecast(steps=len(test_data))
        
        # Plot actual train data, test data, and predictions
        ax = train_data.plot(label='Train Data')
        test_predictions_add.plot(ax=ax, label='Predictions')
        test_data.plot(ax=ax, label='Test Data')
        ax.legend()
        ax.set_title('Holt-Winters Exponential Smoothing Forecast')
        plt.show()
        
        # Calculate and print RMSE for test predictions
        rmse = np.sqrt(mean_squared_error(test_data, test_predictions_add))
        print("RMSE:", rmse)
        
        # Fit final model on whole dataset to forecast future periods (next quarter - 3 months)
        final_model = ExponentialSmoothing(
            data_monthly,
            trend='add',
            seasonal='mul',
            seasonal_periods=12
        ).fit()
        
        forecast_steps = 3  # next quarter
        final_predictions = final_model.forecast(steps=forecast_steps)
        
        # Plot entire dataset and forecast
        ax = data_monthly.plot(label='Historical Data')
        final_predictions.plot(ax=ax, label='Forecast')
        ax.legend()
        ax.set_xlabel('Month')
        ax.set_ylabel('Number of Passengers')
        ax.set_title('Final Forecast for Next 3 Months')
        plt.show()



OUTPUT:


<img width="513" height="314" alt="498120490-3842cf6e-b5dd-474a-bdcd-ff23b4cdfab0" src="https://github.com/user-attachments/assets/b28527ca-2b02-4e55-bfed-a0f96dcebec7" />


<img width="795" height="572" alt="498120517-70113838-1678-4e90-9b38-83190340554e" src="https://github.com/user-attachments/assets/2905061e-59af-4890-a1c7-213db397be9d" />


<img width="896" height="610" alt="498120532-f883d1a0-5d4c-4bec-97ad-08a770778c63" src="https://github.com/user-attachments/assets/52fc421c-2ea8-4c36-a480-57c28d1a2c86" />


<img width="794" height="580" alt="498120557-be30a7d8-8b1f-4ff2-ac4a-21d7b605d613" src="https://github.com/user-attachments/assets/f8fb8609-e288-4c3c-8a1b-36d1d72f5363" />


<img width="948" height="622" alt="498120603-64e445ae-5bfd-47f7-a21c-7c00def92566" src="https://github.com/user-attachments/assets/33b9971c-fbdd-4013-b51b-9a4b4b1c9e5e" />


RESULT:


The result of the Holt-Winters method is a forecasted value or set of future values for a time series, reflecting its trend and seasonality.


        
