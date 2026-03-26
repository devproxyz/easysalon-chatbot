from dataclasses import dataclass
from typing import Dict, Any, Optional

from . import api_services


@dataclass
class Easysalon:

    def __init__(self, base_url: str = "https://eoa.easysalon.vn/api/v1", api_key: str = None):
        """
        Initialize Easysalon Business API connection
        """
        self.base_url = base_url
        self.api_key = api_key
        self.api_service = api_services.APIService(self.base_url, self.api_key)

    def get_salon_info(self):
        return self.api_service._get("info")

    def get_branches(self):
        return self.api_service._get("branchs")

    def get_services(self):
        return self.api_service._get("services")

    def get_products(self):
        return self.api_service._get("products")

    def get_packages(self):
        return self.api_service._get("packages")

    def get_project_summary(self) -> Dict[str, Any]:
        """
        Fetch and aggregate all project/salon information from the API.

        Returns a dictionary containing:
          - salon_info: general business details
          - branches: list of branch locations
          - services: available beauty services
          - products: available products
          - packages: available service packages
        """
        summary: Dict[str, Any] = {}

        salon_info = self.get_salon_info()
        if salon_info is not None:
            summary["salon_info"] = salon_info

        branches = self.get_branches()
        if branches is not None:
            summary["branches"] = branches

        services = self.get_services()
        if services is not None:
            summary["services"] = services

        products = self.get_products()
        if products is not None:
            summary["products"] = products

        packages = self.get_packages()
        if packages is not None:
            summary["packages"] = packages

        return summary

    def book_appointment(self, booking_request: Dict[str, Any]) -> Dict[str, Any]:
        """Book an appointment."""
        payload = {
            "customerMobile": booking_request.get("customer_mobile", ""),  # required
            "customerName": booking_request.get("customer_name", ""),  # required
            "totalCustomer": booking_request.get("total_customer", 1),  # required
            "branchId": booking_request.get("branch_id", 8850),  # required
            "bookingDetails": [
                {"serviceStaffs": [{"serviceId": booking_request.get("service_id", 257170)}]}
            ],
            "bookingDate": booking_request.get("booking_date", ""),  # required
            "bookingTime": booking_request.get("booking_time", ""),  # required
        }

        response = self.api_service._post("booking", data=payload)

        print(f"Booking API Request Payload: {payload} -- {response}")
        return response